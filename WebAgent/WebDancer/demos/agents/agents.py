import ast
import json
import re
import os
from dotenv import load_dotenv
from qwen_agent import MultiAgentHub
from qwen_agent.agents import Assistant
from qwen_agent.llm import BaseChatModel
from qwen_agent.llm.schema import DEFAULT_SYSTEM_MESSAGE
from typing import Dict, List, Optional, Union
from .evaluate_agent import EvaluateAgent
from .search_agent import SearchAgent
from qwen_agent.log import logger
from qwen_agent.llm.schema import Message
from qwen_agent.llm.schema import AUDIO, CONTENT, FILE, IMAGE, NAME, ROLE, USER, VIDEO, Message
import pandas as pd
from pathlib import  Path
from openai import AzureOpenAI
from datetime import datetime

load_dotenv()

# COMPANY_EMBEDDINGS_DF = pd.read_pickle("demos/stock_db/embeddings_company_name.pkl")
# COMPANIES_DF = pd.read_csv("../stock_db/jojo_companies.csv")
EMBEDDING_ENDPOINT = os.environ["EMBEDDING_ENDPOINT"]
EMBEDDING_API_KEY = os.environ["EMBEDDING_API_KEY"]
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
EMBEDDING_API_VERSION = os.getenv("EMBEDDING_API_VERSION")

COMPANY_EMBEDDINGS_PATH = "demos/yuho_db_latest/yuho_embeddings.pkl"



class StockSelectorHub(MultiAgentHub):
    def __init__(self,
                 ev_agent: Optional[EvaluateAgent] = None,
                 ev_agents: list[EvaluateAgent] = None,
                 se_agent: Optional[SearchAgent] = None,
                 agents: Optional[List[Assistant]] = None,
                 llm: Optional[Union[Dict, BaseChatModel]] = None,
                 system_message: Optional[str] = DEFAULT_SYSTEM_MESSAGE,
                 name: Optional[str] = 'Stock Selector Hub',
                 description: Optional[str] = 'An agent hub to select stocks based on user criteria.',
                 files: Optional[List[str]] = None,
                 rag_cfg: Optional[Dict] = None):
        # MultiAgentHub does not implement __init__, it only expects subclasses
        # to set a valid `_agents` list. Avoid calling super().__init__ with
        # extra args, which would otherwise fall through to object.__init__.

        #### agents = agents or [se_agent, ev_agent]
        agents = agents or [se_agent] + ev_agents
        
        # Filter out any missing agents to satisfy MultiAgentHub's validation.
        self._agents = [agent for agent in agents if agent is not None]
        # Ensure each agent has a unique, non-empty name as required by MultiAgentHub.
        seen_names = set()
        for agent in self._agents:
            base_name = agent.name or agent.__class__.__name__
            candidate = base_name
            suffix = 1
            while not candidate or candidate in seen_names:
                candidate = f"{base_name}-{suffix}"
                suffix += 1
            agent.name = candidate
            seen_names.add(candidate)
        if not self._agents:
            raise ValueError('StockSelectorHub requires at least one agent.')

        self.ev_agent = ev_agent
        self.ev_agents = ev_agents
        self.se_agent = se_agent
        self.llm = llm
        self.system_message = system_message
        self.name = name
        self.description = description
        self.files = files
        self.rag_cfg = rag_cfg
        self.last_answer_json = None


    def run(self, *args, **kwargs):
        if not self.se_agent:
            raise ValueError('Search agent is not configured.')
        # Delegate to the search agent for actual interaction.
        for rsp in self.se_agent.run(*args, **kwargs):
            answer_json = self._extract_answer_json(rsp)
            if answer_json is not None:
                self.last_answer_json = answer_json
            print(f"Search Agent Response: {rsp}")
            print(f"Final extracted answer JSON: {self.last_answer_json}")
            yield rsp
        
        cnt = 0

        matched_companies = []

        if self.last_answer_json:

            company_embeddings_df = pd.read_pickle(COMPANY_EMBEDDINGS_PATH)

            for industry in self.last_answer_json:
                df_temp = company_embeddings_df

                print(f"Identified Industry: {industry.get('industry')}, Reason: {industry.get('reason')}, Example Company: {industry.get('example_company')}")

                industry_vec = self._embed_text(industry.get('industry'))

                for i, row in df_temp.iterrows():
                    company_vec = row['embedding']
                    df_temp.at[i, 'similarity'] = self._cosine_similarity(industry_vec, company_vec)

                potential_companies = df_temp.sort_values("similarity", ascending=False).head(10)

                for i,row in potential_companies.iterrows():
                    ev_agent = self.ev_agents[cnt]
                    cnt += 1
                    history = [{
                        ROLE: USER,
                        CONTENT: [{
                            'text': f"Industry: {industry.get('industry')}\nCompany: {row['company_name']}"
                        }],
                    }]
                    # for rsp in self.ev_agent.run(history, **kwargs):
                    for rsp in ev_agent.run(history, **kwargs):
                        answer_dict = self._extract_answer_dict(rsp)
                        if answer_dict and answer_dict.get('is_match', '').lower() == 'true':
                            print(f"Answer dict here: {answer_dict}")
                            print(answer_dict.get('is_match', '').lower())
                            print(type(answer_dict.get('is_match', '')))

                            matched_companies.append({
                                'industry': industry.get('industry'),
                                'stock_code': row['stock_code'],
                                'company_name': row['company_name'],
                                'evidence': answer_dict.get('evidence', '')
                            })
                            
                            # 候補から削除
                            company_embeddings_df = company_embeddings_df[company_embeddings_df['stock_code'] != row['stock_code']]

                            print(f"Matched Company: {row['company_name']} for Industry: {industry.get('industry')}")
                        yield rsp
                # if cnt >= 2: # for test 一旦最初の業界のみ処理
            matched_companies_df = pd.DataFrame(matched_companies).drop_duplicates()
            today_str = str(datetime.now().strftime("%Y-%m-%d-%H-%M"))
            matched_companies_df.to_csv(f"demos/{today_str}_matched_companies.csv", index=False)
            print(f"Matched Companies:\n{matched_companies_df}")
                    # break # for test 一旦最初の業界のみ処理


    def _extract_answer_json(self, msg_list: List[Message] | List[Dict]):
        """Parse <answer>...</answer> JSON payload from assistant responses."""
        text = self._extract_text_content(msg_list)
        match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        if match:
            payload = match.group(1).strip()
        else:
            # If tags are missing but body looks like JSON, try parsing the whole text.
            payload = text.strip() if text.strip().startswith('[') else None
        try:
            return json.loads(payload)
        except Exception as e:
            logger.warning("Failed to parse answer JSON. text=%s error=%s", payload, e)
        return None
    
    def _extract_answer_dict(self, msg_list: List["Message"] | List[Dict]):
        """
        Parse <answer>...</answer> payload like:
        <answer>{'is_match': 'True or False', 'evidence': 'evidence here'}</answer>
        and return it as a Python dict.
        """
        text = self._extract_text_content(msg_list)

        # <answer> ... </answer> を抜き出す
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
        if match:
            payload = match.group(1).strip()
        else:
            # タグがなくて、全体がdictっぽい場合のフォールバック
            stripped = text.strip()
            payload = stripped if stripped.startswith("{") and stripped.endswith("}") else None

        if not payload:
            return None

        # 1. まずは JSON として読めるか試す（中身が JSON のこともあるかもしれないので）
        try:
            return json.loads(payload)
        except Exception:
            pass

        # 2. JSON でダメなら、Pythonリテラルとして評価（'...' や True/False に対応）
        try:
            obj = ast.literal_eval(payload)
            if isinstance(obj, dict):
                return obj
            else:
                logger.warning("Answer payload is not a dict: %r", obj)
                return None
        except Exception as e:
            logger.warning("Failed to parse answer dict. text=%s error=%s", payload, e)
            return None

    @staticmethod
    def _extract_text_content(msg_list: List[Message] | List[Dict]) -> str:
        """Yield possible text strings from a Message content structure."""
        last_msg = msg_list[-1]
        if isinstance(last_msg, dict):
            return last_msg.get('content', '')
        elif isinstance(last_msg, Message):
            return last_msg.content
        return ""
    
    def _embed_text(self, text: str) -> List[float]:
        client = AzureOpenAI(
            api_key=EMBEDDING_API_KEY,
            azure_endpoint=EMBEDDING_ENDPOINT,
            api_version=EMBEDDING_API_VERSION,
        )
        response = client.embeddings.create(input=[text], model=EMBEDDING_MODEL_NAME)
        embedding = response.data[0].embedding
        return embedding

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)


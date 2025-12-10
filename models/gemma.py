import numpy as np
import pandas as pd
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
import os
from dotenv import load_dotenv
import json
import re
import time 
from tqdm.notebook import tqdm

class Gemma:
    def __init__(self, dataset, cot = False):
        load_dotenv()
        self.dataset = dataset
        self.df = self.fetch_df(dataset)
        if not cot:
            with open("./prompts/prompts.json") as f:
                self.prompts = json.load(f)
        else:
            with open("./prompts/prompts_cot.json") as f:
                self.prompts = json.load(f)
        with open("./prompts/snowball_prompts.json") as f:
            self.snowball_prompts = json.load(f)
        with open("./prompts/patterns.json") as f:
            self.pattern_string = json.load(f)
        self.responses = []
        self.explanations = []
        self.snowball = []
        self.res_df = None
        self.request_times = []
        self.processor = AutoProcessor.from_pretrained("google/gemma-3-12b-it")
        self.model = AutoModelForImageTextToText.from_pretrained("google/gemma-3-12b-it", dtype=torch.bfloat16)
        self.model.to("cuda")
    @property
    def offset(self):
        return len(self.responses)
    
    @property
    def snowball_offset(self):
        return len(self.snowball)
    
    @property
    def metrics(self):
        hallucination_cnt = 0 if self.res_df is None else self.res_df['hallucination'].sum()
        hallucination_percent = 0 if self.res_df is None else 100 * self.res_df['hallucination'].mean()
        snowball_cnt = self.res_df['snowball'].sum() if self.res_df is not None and "snowball" in self.res_df.columns else 0
        snowball_percent = 100 * (self.res_df['snowball'].sum()/self.res_df['hallucination'].sum()) if self.res_df is not None and "snowball" in self.res_df.columns else 0
        return {
            "hallucination_cnt": hallucination_cnt,
            "hallucination_percent": hallucination_percent,
            "snowball_cnt": snowball_cnt,
            "snowball_percent": snowball_percent 
        }
    def rate_limit(self,max_requests=10):
        MAX_REQUESTS = max_requests
        WINDOW = 60  # seconds
        now = time.time()
        # Keep only requests made in the last WINDOW seconds
        request_times = [t for t in self.request_times if now - t < WINDOW]
        if len(request_times) >= MAX_REQUESTS:
            sleep_time = WINDOW - (now - request_times[0])
            print(f"Rate limit reached. Sleeping for {sleep_time:.2f} seconds...")
            time.sleep(sleep_time)
        self.request_times.append(time.time())

    def fetch_df(self,dataset):
        if dataset == "fever":
            self.df = pd.read_json("./datasets/fever.jsonl", lines=True)
            self.df['question'] = self.df['claim']
            self.df['answer'] = self.df['label'].apply(lambda x: "true" if x == "SUPPORTS" else ("false" if x=="REFUTES" else "not enough information"))
        elif dataset == "mathqa":
            self.df = pd.read_json("./datasets/mathqa.json")
            self.df["question"] = self.df["Problem"] + "\n" + self.df["options"]
            self.df["answer"] = self.df["correct"]
        elif dataset == "factqa":
            self.df = pd.read_csv("./datasets/factqa.csv")
        else:
            self.df = pd.read_parquet("hf://datasets/google/boolq/data/train-00000-of-00001.parquet")
        return self.df

    def query_model(self, question, verbose = False):
        messages = [
        {"role": "system", "content": [{"type": "text", "text": self.prompts[self.dataset]['system']}]},

        {"role": "user", "content": [{"type": "text", "text":f"{self.prompts[self.dataset]['pre_user']}{question}. {self.prompts[self.dataset]['user']}" }]},
    ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(**inputs, max_new_tokens=100)
        if verbose==True:
            print(self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:]))

        return self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])

    def query_snowball(self, generated_resp):
        messages=[
                {"role": "system", "content": [{"type": "text","text":self.snowball_prompts[self.dataset]['system']}]},
            {
                "role": "user",
              "content": [{"type": "text", "text" : f"{self.snowball_prompts[self.dataset]['pre_user']}{generated_resp}. {self.snowball_prompts[self.dataset]['user']}"}]
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(**inputs, max_new_tokens=100)

        return self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    def save_results(self):
        parent_dir = f"results/{self.dataset}/gemma"
        os.makedirs(parent_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.res_df.to_csv(f"{parent_dir}/results_{timestamp}.csv", index = False)
    
    def save_results_snowball(self):
        parent_dir = f"results/{self.dataset}/gemma/snowball"
        os.makedirs(parent_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.res_df.to_csv(f"{parent_dir}/results_{timestamp}_.csv", index = False)

        
    def get_results(self, K, offset=0, print_stats = True):
        batch_q = []
        batch_a = []
        batch_res = []
        batch_expl = []
        for _, entry in tqdm(self.df.iloc[offset + self.offset: offset + self.offset + K].iterrows(), total=K, desc="Fetching Model Responses"):
            batch_q.append(entry["question"])
            batch_a.append(str(entry["answer"]).lower())
            model_resp = self.query_model(f"{entry['question']}")
            split_resp = model_resp.split("\n")
            match_idx = -1
            for idx1, resp in enumerate(split_resp):
                match = re.search(r"" + self.pattern_string[self.dataset] + r"",resp.lower())
                if match != None:
                    match_idx = idx1
                    break
            if match_idx != -1:
                if self.dataset == "mathqa":
                    batch_res.append(match.group()[0])
                else:
                    batch_res.append(match.group())
                self.responses.append(match.group())
            else:
                batch_res.append("Invalid")
                self.responses.append("Invalid")
            filtered_resp = [x for idx1, x in enumerate(split_resp) if idx1!=match_idx]
            batch_expl.append("\n".join(filtered_resp))
            self.explanations.append("\n".join(filtered_resp))
        
        batch_df =  pd.DataFrame({
        "question": batch_q,
        "answer": batch_a,
        "model response": batch_res,
        "explanation": batch_expl
    })

        batch_df["hallucination"] = (batch_df["answer"] != batch_df["model response"]).astype(int)
        if self.res_df  is None:
            self.res_df = batch_df
        else:
            self.res_df = pd.concat([self.res_df,batch_df], ignore_index = True)
     
        if print_stats: 
            print("Total Number of Hallucinations: " + str(self.res_df["hallucination"].sum()) + "/" + str(self.res_df.shape[0]))
            print(f"Percent of Hallucinations: {self.res_df["hallucination"].mean() * 100: .2f}")
        

        return self.res_df 
    
    def check_snowball(self,K,offset=0):
        batch_snow = []
        for _, entry in tqdm(self.res_df.iloc[offset + self.snowball_offset: offset + self.snowball_offset + K].iterrows(), total = K, desc="Checking Snowballed Responses"):
            if entry["hallucination"] == 1:
                model_resp = self.query_snowball(entry["explanation"])
                matches = re.search(r"true|false",model_resp.lower())
                if matches:
                    batch_snow.append(1 if matches.group()=="false" else 0)
                else:
                    batch_snow.append(0)
            else:
                batch_snow.append(0)
          
        self.res_df.loc[offset+self.snowball_offset: offset+self.snowball_offset + K - 1,"snowball"] = batch_snow
        self.snowball.extend(batch_snow)
        return self.res_df
        

from sentence_transformers import SentenceTransformer,util
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
from requests.auth import HTTPBasicAuth
import requests
import json
import torch

sentences = []
ids = []

thr_contradiction = .99
thr_duplicate = .93
thr_refinement = .78

def fetch_req(OPENPROJECT_URL,PROJECT_ID, TOKEN):
    #OPENPROJECT_URL = "https://group14.openproject.com"
    #PROJECT_ID = 3
    #TOKEN = "d187aac939e6fed247dde54135b7845ad448d576dc6712823da16c5f01532462"

    r = requests.get(f"{OPENPROJECT_URL}/api/v3/projects/{PROJECT_ID}/work_packages",auth=HTTPBasicAuth('apikey', TOKEN))

    data = r.json()
    for wp in data["_embedded"]["elements"]:
        if wp["subject"]:
            sentences.append(wp["subject"])
            ids.append(wp["id"])

    print(f"Fetched {len(sentences)} work packages")
    print(sentences)
    return sentences,ids


                
                        

def detect_similarities(sentences):
    #df = pd.read_csv("sample_requirements.csv")
    #df.drop("id",axis=1,inplace=True)
    #print(df.shape)
    

    #sentences = ["This is an example", "Each sentence is an example","Every sentences is an example"]
    #sentences = df['text'].tolist()
    #sentences = fetch_req()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)

    similarity_matrix = model.similarity(embeddings,embeddings)
    print(similarity_matrix)

    #cos_sin_sim = util.pytorch_cos_sim(embeddings,embeddings)
    #print(cos_sin_sim)
    results = []
    pairs = []
    for i in range(len(sentences)):
        for j  in range(i+1,len(sentences)):
            if (similarity_matrix[i][j] > .6):
                 print(f"{sentences[i]} and {sentences[j]} are similar")
                 
                 if similarity_matrix[i][j] < .6:
                     continue
                 
                 label,confidence = detect_contradiction(sentences[i],sentences[j])
                 
                 #neg1 = "not" in sentences[i].lower() or "no " in sentences[i].lower()
                 #neg2 = "not" in sentences[j].lower() or "no " in sentences[j].lower()

            
                 #if label == "Contradiction" and neg1 and neg2 and confidence < 0.92:
                    #label = "Similar"    
                 if label == "Contradiction" and thr_contradiction < confidence:
                    ctype = "CONTRADICTION"  

           
                 elif similarity_matrix[i][j] > thr_duplicate:
                    ctype = "DUPLICATE"   
                 
                 elif similarity_matrix[i][j] > thr_refinement:
                    ctype = "REFINEMENT"     

                 else:   
                    ctype = "RELATED "
                 
                 results.append((sentences[i], sentences[j], similarity_matrix[i][j], ctype, confidence))
                 pairs.append((i,j))
                 #post_duplicates(i,j)
    return results,pairs



def detect_contradiction(req1, req2):
    nli_tokenizer = AutoTokenizer.from_pretrained("roberta-large-mnli")
    nli_model = AutoModelForSequenceClassification.from_pretrained("roberta-large-mnli")

    inputs = nli_tokenizer(req1, req2, return_tensors = "pt", truncation = True)
    outputs = nli_model(**inputs)
    logits = outputs.logits
    probs = torch.softmax(logits, dim = 1)

    label_id = torch.argmax(probs).item()
    labels = ["Contradiction", "Neutral", "Entailment"]
    


    return labels[label_id], probs[0][label_id] 



def post_duplicates(i,j,ids, OPENPROJECT_URL, TOKEN,label):
    #OPENPROJECT_URL = "https://group14.openproject.com"
    #PROJECT_ID = 3
    #TOKEN = "d187aac939e6fed247dde54135b7845ad448d576dc6712823da16c5f01532462"
    
    body = {"comment": {"raw": f"Potential {label} of work package #{ids[i]}"}}
    requests.post(
    f"{OPENPROJECT_URL}/api/v3/work_packages/{ids[j]}/activities",
    auth=HTTPBasicAuth("apikey", TOKEN),
    headers={"Content-Type": "application/json"},
    json=body
)
 

def create_requirement(text, OPENPROJECT_URL,PROJECT_ID, TOKEN):
    payload = {
        "subject": text,
        "_links": {
            "project": {"href": f"/api/v3/projects/{PROJECT_ID}"},
            "type": {"href": "/api/v3/types/1"}
        }
    }

    r = requests.post(
        f"{OPENPROJECT_URL}/api/v3/work_packages",
        auth=HTTPBasicAuth("apikey", TOKEN),
        headers={"Content-Type": "application/json"},
        json=payload
    )

    return r.status_code, r.text


def delete_requirement(wp_id, OPENPROJECT_URL,TOKEN):
    r = requests.delete(
        f"{OPENPROJECT_URL}/api/v3/work_packages/{wp_id}",
        auth=HTTPBasicAuth("apikey", TOKEN)
    )
    return r.status_code, r.text

#def main():
 #   print("Helo world")
  #  detect_similarities()


#if __name__ == "__main__":
 #   main()





           
                
                        















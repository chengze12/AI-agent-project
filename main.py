# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.


# import requests
# non-stream process
# url="http://localhost:11434/api/generate"
# data={"model":"llama3","prompt":"100+100 等于多少","stream":False}
#
# res=requests.post(url,json=data)
#
# print(res.json()["response"])


import requests
import json
# stream process
url="http://localhost:11434/api/generate"
data={"model":"llama3","prompt":"100+100 等于多少，得到的结果再乘 10","stream":True}

res=requests.post(url,json=data,stream=True)

for line in res.iter_lines():
    if line:
        chunk=json.loads(line)
        if "response" in chunk:
            print(chunk["response"],end="",flush=True)
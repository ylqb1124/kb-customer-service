# synonyms_augment.py
import random
import json
import os

SYNONYMS = {
    "怎么": ["如何", "怎样"],
    "查询": ["查看", "了解"],
    "订单": ["购买记录", "交易"],
    "退款": ["退钱", "返还"],
    "物流": ["快递", "配送"],
    "申请": ["提交申请", "办理"],
    "修改": ["更改", "调整"],
    "需要": ["要求", "必须"]
}

def simple_synonym_replace(text):
    """最简单的同义词替换"""
    flag = 0
    for word, syns in SYNONYMS.items():
        if word in text and random.random() > 0.5:
            text = text.replace(word, random.choice(syns), 1)
            flag = 1
    return flag, text

with open("./raw/output.json", "r", encoding="utf-8") as f:
    data = json.load(f)

ls = []

for item in data:
    flag, text = simple_synonym_replace(item["instruction"])
    if flag == 1:
        item["instruction"] = text
        ls.append(item)


out_dir = "./processed"
# 确保out_dir存在
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

print("数据增强生效的样本数量:", len(ls))
# for i, item in enumerate(ls):
#     print(item["instruction"], item["output"])
#     if i == 10:
#         break


data.extend(ls)

with open(out_dir+"/aug_output.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=4)
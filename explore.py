import json

from llm_sdk import Small_LLM_Model


model = Small_LLM_Model()
path = model.get_path_to_vocab_file()
print(path)

# input_ids = model.encode("What is the sum of 2 and 3?")
# print(input_ids)
# print(type(input_ids))

# first_line = input_ids.tolist()[0]
# for token_id in first_line:
#     text = model.decode([token_id])
#     print(f"{token_id} -> {text}")

# print(model.decode([15]))
# print(model.decode([24]))

# input_ids = model.encode("The capital of France is").tolist()[0]
# logits = model.get_logits_from_input_ids(input_ids)
# print(len(logits))
# max_logit = max(logits)
# print(max_logit)
# max_index = logits.index(max_logit)
# print(max_index)
# print(model.decode([max_index]))

with open(path) as f:
    data = json.load(f)
# print(len(data))
# print(data["Ġis"])
# print(data["ĠParis"])
# print(data["?"])

# print(model.decode([151643]))
# print(model.decode([151645]))
# print(model.decode([151935]))

text_id: dict[int, str] = {}
for text, id in data.items():
    text_id[id] = text
print(text_id[374])
print(text_id[12095])
input_ids = model.encode(" café").tolist()[0]
for token_id in input_ids:
    print(text_id[token_id])

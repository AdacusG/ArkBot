from unsloth import FastLanguageModel
from transformers import TextStreamer

# 1. Load your fine-tuned model and adapter
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "ark_lora_model", # Point to your saved folder
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Enable fast inference mode
FastLanguageModel.for_inference(model)

# 3. Create your prompt using the exact same chat template
messages = [
    {"role": "system", "content": "You are an expert ARK: Survival Evolved guide."},
    {"role": "user", "content": "How do I tame a Giganotosaurus?"}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize = True,
    add_generation_prompt = True,
    return_tensors = "pt",
).to("cuda")

# 4. Stream response directly to your terminal screen
text_streamer = TextStreamer(tokenizer, skip_prompt=True)
_ = model.generate(
    input_ids = inputs, 
    streamer = text_streamer, 
    max_new_tokens = 256,
    temperature = 0.7,
)
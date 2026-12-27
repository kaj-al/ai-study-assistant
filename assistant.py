"""Templates, input validation and Transformer inference with PyTorch."""
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_CHARS = 3000

TASKS = {
    "Summary": "Summarise the text in 3 to 5 short bullet points. Use only facts from the text.",
    "Study cards": "Create 3 study cards from the text. Format each as 'Q:' on one line and 'A:' on the next.",
    "Recommendations": "Give 3 practical study recommendations related to the text, as a numbered list.",
}

SAMPLES = {
    "Photosynthesis": "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen. It takes place in the chloroplasts.",
    "Neural networks": "A neural network is made of layers of connected units. Each connection has a weight. During training, backpropagation computes gradients and an optimiser updates the weights to reduce the loss.",
}


def build_messages(task, text):
    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter some text or pick a sample.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text is too long (limit: {MAX_CHARS} characters).")
    if task not in TASKS:
        raise ValueError("Please choose a valid task.")
    return [
        {"role": "system", "content": f"You are a helpful study assistant. {TASKS[task]}"},
        {"role": "user", "content": text},
    ]


class StudyAssistant:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
        self.model.eval()

    def generate(self, task, text):
        prompt = self.tokenizer.apply_chat_template(
            build_messages(task, text), tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=300, do_sample=False, max_time=90)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

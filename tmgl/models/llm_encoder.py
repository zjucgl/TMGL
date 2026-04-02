import torch
import torch.nn as nn
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError as e:
    raise ImportError("缺少 transformers，请在当前环境执行: python -m pip install transformers huggingface_hub accelerate") from e


def ensure_tokenizer_padding(tokenizer, model=None):
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            if model is not None:
                model.resize_token_embeddings(len(tokenizer))

    if model is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            generation_config.pad_token_id = tokenizer.pad_token_id

class LLMEncoder(nn.Module):
    def __init__(
        self,
        model_name="Qwen/Qwen2.5-3B",
        freeze=True,
        device=None,
        max_length=512,
        model_dtype="auto",
        hidden_layer=None,
    ):
        super(LLMEncoder, self).__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.freeze = freeze
        self.max_length = max_length
        self.hidden_layer = hidden_layer

        load_dtype = self._resolve_model_dtype(model_dtype)

        print(f"Loading LLM: {model_name}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=load_dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
            ensure_tokenizer_padding(self.tokenizer, self.model)
            self.hidden_size = self.model.config.hidden_size
            self.num_hidden_layers = getattr(self.model.config, "num_hidden_layers", None)
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_name}. Please ensure it is downloaded. Error: {e}")

        if self.hidden_layer is not None:
            if self.num_hidden_layers is None:
                raise RuntimeError("The loaded LLM does not expose num_hidden_layers in config.")
            if not (1 <= int(self.hidden_layer) <= int(self.num_hidden_layers)):
                raise ValueError(
                    f"hidden_layer must be in [1, {self.num_hidden_layers}], got {self.hidden_layer}"
                )

        if freeze and self.model:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.eval()

    def _resolve_model_dtype(self, model_dtype):
        if self.device.type != "cuda":
            return torch.float32

        if model_dtype == "float16":
            return torch.float16
        if model_dtype == "bfloat16":
            return torch.bfloat16
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def forward(self, text_list):
        inputs = self.tokenizer(
            text_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        if self.freeze:
            with torch.inference_mode():
                outputs = self.model(
                    **inputs,
                    output_hidden_states=self.hidden_layer is not None,
                    return_dict=True,
                )
        else:
            outputs = self.model(
                **inputs,
                output_hidden_states=self.hidden_layer is not None,
                return_dict=True,
            )

        if self.hidden_layer is None:
            hidden_state = outputs.last_hidden_state
        else:
            hidden_state = outputs.hidden_states[int(self.hidden_layer)]
        attention_mask = inputs.attention_mask.unsqueeze(-1)

        embeddings = torch.sum(hidden_state * attention_mask, dim=1) / torch.sum(attention_mask, dim=1)

        return embeddings.float()

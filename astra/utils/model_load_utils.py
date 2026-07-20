from typing import List
from transformers import GPT2Tokenizer, BertTokenizer

def load_pretrained_reg_model(pretrained_model_path: str,
                              target_name: List[str],
                              freeze: bool = True):

    from astra.model import EmbeddingTunedModel

    tokenizer = BertTokenizer(vocab_file=f"{pretrained_model_path}/../../vocab.txt", 
                              clean_up_tokenization_spaces=True, 
                              do_basic_tokenize=False, 
                              do_lower_case=False)

    model = EmbeddingTunedModel.from_pretrained_bias_model(pretrained_path=pretrained_model_path, 
                                                           tokenizer=tokenizer, 
                                                           target_name=target_name)
    if freeze:
        model.eval()
        model.requires_grad_(False)

    return model, tokenizer


def load_pretrained_gen_model(pretrained_model_path: str,
                              freeze: bool = True):

    from astra.model import GPTForCausalLM

    tokenizer = GPT2Tokenizer(vocab_file=f"{pretrained_model_path}/../../vocab.json",
                              merges_file=f"{pretrained_model_path}/../../merges.txt",
                              clean_up_tokenization_spaces=True)

    tokenizer.add_special_tokens({
        "pad_token": "[PAD]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "unk_token": "[UNK]"
        })

    model = GPTForCausalLM.from_pretrained(pretrained_model_path)

    if freeze:
        model.eval()
        model.requires_grad_(False)

    return model, tokenizer

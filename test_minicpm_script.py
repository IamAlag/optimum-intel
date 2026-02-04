from optimum.intel.openvino import OVModelForVisualCausalLM
from transformers import AutoProcessor
from PIL import Image
import requests


model_id = "Alag2005/tiny-minicpm-o2_6-test"


def main() -> None:
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    prompt = "<|im_start|>user\n(<image>./</image>)\nWhat is in the image?<|im_end|>\n<|im_start|>assistant\n"

    image_url = (
        "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/"
        "d5fbbd1a-d484-415c-88cb-9986625b7b11"
    )
    image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

    model = OVModelForVisualCausalLM.from_pretrained(model_id, trust_remote_code=True)

    inputs = processor([prompt], [image], return_tensors="pt")

    result = model.generate(**inputs, max_new_tokens=20)

    print(processor.tokenizer.batch_decode(result[:, inputs["input_ids"].shape[1] :]))


if __name__ == "__main__":
    main()

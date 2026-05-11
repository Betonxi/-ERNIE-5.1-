# -*- coding: utf-8 -*-
# pip install openai
from openai import OpenAI

client = OpenAI(
    api_key="7b97b5e65d1248169aab2d56f67d2b0fbcb146a2",  # Access聽Token灞炰簬涓汉璐︽埛鐨勯噸瑕侀殣绉佷俊鎭紝璇疯皑鎱庣鐞嗭紝鍒囧繉闅忔剰瀵瑰鍏紑,
    base_url="https://aistudio.baidu.com/llm/lmapi/v3",  # aistudio 澶фā鍨?api 鏈嶅姟鍩熷悕
)

chat_completion = client.chat.completions.create(
    model="ernie-5.1",
    messages=[
    {
        "role": "user",
        "content": "浣犲ソ"
    },
    {
        "role": "assistant",
        "content": "浣犲ソ锛佹垜鏄櫨搴﹀叕鍙哥爺鍙戠殑鐭ヨ瘑澧炲己澶ц瑷€妯″瀷锛屼腑鏂囧悕鏄枃蹇冧竴瑷€锛岃嫳鏂囧悕鏄疎RNIE Bot銆傛垜鍩轰簬Transformer缁撴瀯锛屼緷鎵榩addlepaddle椋炴〃鍜屾枃蹇冨ぇ妯″瀷鐮斿彂锛屾洿鎿呴暱涓枃锛屼篃浼氳嫳鏂囷紝鍏朵粬璇█姝ｅ湪瀛︿範涓€傛垜鍙互甯綘瀹屾垚鐭ヨ瘑闂瓟銆佹枃鏈垱浣溿€佺煡璇嗘帹鐞嗐€佹暟瀛﹁绠椼€佷唬鐮佺悊瑙ｄ笌缂栧啓銆佺炕璇戠瓑浠诲姟锛屼篃鑳介櫔浣犺亰澶┿€佸垎浜瑧璇濄€佽鏁呬簨銆傝闂湁浠€涔堟垜鍙互甯綘鐨勫悧锛?
    },
    {
        "role": "user",
        "content": "鍦ㄨ繖閲岃緭鍏ヤ綘鐨勯棶棰?
    }
],
    stream=True,
    extra_body={
        "web_search": {
            "enable": True
        }
    },
    max_completion_tokens=65536
)

for chunk in chat_completion:
    if not chunk.choices or len(chunk.choices) == 0:
        continue
    if hasattr(chunk.choices[0].delta, "reasoning_content") and chunk.choices[0].delta.reasoning_content:
        print(chunk.choices[0].delta.reasoning_content, end="", flush=True)
    else:
        print(chunk.choices[0].delta.content, end="", flush=True)

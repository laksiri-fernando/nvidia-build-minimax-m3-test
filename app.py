from langchain_nvidia_ai_endpoints import ChatNVIDIA
import dotenv
import os

dotenv.load_dotenv()

client = ChatNVIDIA(
  model="minimaxai/minimax-m3",
  # api_key="$NVIDIA_API_KEY",
  api_key=os.getenv("NVIDIA_API_KEY"),
  temperature=1,
  top_p=0.95,
  max_completion_tokens=8192,
)
lc_messages = [{"role":"user","content":"Give me the content of a simple python hello world program."}]
# MiniMax-M3 is multimodal. For image input, pass a content list to a
# HumanMessage (a public URL or a base64 data URI):
#   from langchain_core.messages import HumanMessage
#   lc_messages = [HumanMessage(content=[
#       {"type": "text", "text": "Describe this."},
#       {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
#   ])]
# For video input, use the Python or Shell snippet (video_url part).

response = client.invoke(lc_messages)
if response.additional_kwargs and "reasoning_content" in response.additional_kwargs:
  print(response.additional_kwargs["reasoning_content"])
print(response.content)
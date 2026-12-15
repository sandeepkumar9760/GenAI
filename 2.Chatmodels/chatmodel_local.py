from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task='text-generation',
    pipeline_kwargs={
        "do_sample": False,         
        "max_new_tokens": 100,
        "return_full_text": False,  

    },
)

chat = ChatHuggingFace(llm=llm)
result = chat.invoke("do you know who is virat kohli?")

print(result.content)



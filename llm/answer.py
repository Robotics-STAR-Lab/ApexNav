from llm.utils.only_answer import only_answer


def _get_option(client, name, default=None):
    if isinstance(client, dict):
        return client.get(name, default)
    return getattr(client, name, default)


def get_answer(client, prompt=None):
    client_name = _get_option(client, "llm_client", client)
    if client_name == "cache_only":
        raise ValueError(f"No cached answer for {prompt!r}. Live LLM requests are disabled.")
    if client_name in (None, "none", "disabled", ""):
        return [], ""
    if client_name == "deepseek":
        from llm.client.deepseek_answer import deepseek_respond

        respond = deepseek_respond(prompt=prompt)
    elif client_name == "ollama":
        from llm.client.ollama_answer import ollama_respond

        model = _get_option(client, "ollama")
        if not model:
            raise ValueError("The Ollama model name is missing")
        respond = ollama_respond(model=model, prompt=prompt)
    else:
        raise ValueError(f"Unsupported LLM client: {client_name!r}")

    similar_answer = only_answer(respond)
    if similar_answer is None:
        raise ValueError("LLM response does not contain a parseable Answer list")
    return similar_answer, respond

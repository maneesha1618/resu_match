"""
Calls the deployed Hugging Face Space to generate resume bullet rewrites.

The fine-tuned model itself runs remotely on the Space
(maneeshaclement/resumatch-inference), not on this machine — this module
is just a thin client that calls it over HTTP via gradio_client.
"""
from gradio_client import Client

SPACE_ID = "maneeshaclement/resumatch-inference"

_client: Client | None = None


def get_client() -> Client:
    """
    Lazily creates the Space client once, then reuses it — same caching
    pattern as get_vector_store() in retrieval.py.
    """
    global _client
    if _client is None:
        _client = Client(SPACE_ID)
    return _client


def generate_rewrite(bullet_point: str, max_new_tokens: int = 60) -> str:
    """
    Sends a resume bullet to the deployed fine-tuned model and returns
    the improved rewrite.
    """
    client = get_client()
    result = client.predict(
        bullet_point=bullet_point,
        max_new_tokens=max_new_tokens,
        api_name="/generate_rewrite",
    )
    return result


if __name__ == "__main__":
    # Quick manual test — run: python app/inference.py
    test_bullet = "Worked on a Python project"
    rewrite = generate_rewrite(test_bullet)
    print(f"ORIGINAL: {test_bullet}")
    print(f"REWRITE:  {rewrite}")
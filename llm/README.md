# llm/ (empty on purpose)

The course's suggested NeuralBandit++ layout includes an `llm/` folder for
extensions that use language models, such as text embeddings as contexts,
LLM routing or retrieval-augmented agents.

This project's improvement is uncertainty-guided exploration with
Monte Carlo dropout, which does not use a language model, so this folder
is empty. It keeps the shared repository layout intact so code from other
projects can be merged in later.

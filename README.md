# FAQ Chatbot

Part of the CodeAlpha AI Internship (Task 2).

## How it works
1. FAQs are stored in `faqs.json` (edit this to use your own topic).
2. Text is cleaned with NLTK (tokenize, stopwords, lemmatize).
3. TF-IDF vectors + cosine similarity find the closest FAQ.
4. The best answer is shown in a Streamlit chat UI.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py      # chat UI
python chatbot.py         # terminal version
```

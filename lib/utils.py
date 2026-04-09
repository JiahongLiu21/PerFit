import re


def extract_movie(text):
    marker = "] description: "
    marker_pos = text.find(marker)
    if marker_pos == -1:
        raise ValueError("movie description marker not found")
    return text[marker_pos + len(marker):]


def extract_news_cat(text):
    marker = "] article: "
    marker_pos = text.find(marker)
    if marker_pos == -1:
        raise ValueError("news category marker not found")
    return text[marker_pos + len(marker):]


def extract_news_headline(text):
    marker = "Generate a headline for the following article: "
    marker_pos = text.find(marker)
    if marker_pos == -1:
        raise ValueError("news headline marker not found")
    return text[marker_pos + len(marker):]


def get_first_k_tokens(text, k):
    return " ".join(str(text).split()[:k])


name2taskid = {
    "movie_tagging": "LaMP_2M",
    "news_categorize": "LaMP_2N",
    "news_headline": "LaMP_4",
}


extractors = {
    "movie_tagging": extract_movie,
    "news_categorize": extract_news_cat,
    "news_headline": extract_news_headline,
}

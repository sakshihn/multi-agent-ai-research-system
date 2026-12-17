from langchain.tools import tool
import requests
from  bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from dotenv import load_dotenv
from rich import print
load_dotenv()

#creating 1st tool - tavily API key
tavily = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str) -> str:
    """Search the web for recent and reliable information on a topic. Returns Titles, URLs, and snippets"""
    result = tavily.search(query=query, max_results=4)

    #To save the results

    out = []

    for r in result['results']: #key in the output
        out.append( #result[results[multiple lists][each having urls, title, content][]]
            f"Title : {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\r"
        )

    return "\n------\n".join(out)
print(web_search.invoke("What is the recent news of world?"))

#Tool 2 - Beautifulsoup
@tool
def scrape_url(url: str) -> str:
    """Scrape and return the clean text content from a given URL for deeper reading."""
    try: #scrapting the text
        resp = requests.get(url, timeout=8, headers= {"User-Agent" : "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:1000]
    except Exception as e:
        return f"Could not scrape the URL: {str(e)}"

print(scrape_url.invoke("https://www.incredibleindia.gov.in/en/karnataka"))
from data import BookCorpusSession, WikipediaSession

session = BookCorpusSession()
wiki_session = WikipediaSession()

article1 = session.next()
article2 = session.next()
wiki_article1 = wiki_session.next()
wiki_article2 = wiki_session.next()

print(article1[:200])
print(article2[:200])
print(wiki_article1[:200])
print(wiki_article2[:200])

session.close()
wiki_session.close()

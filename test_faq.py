from faq_engine import FAQEngine

faq = FAQEngine()

while True:
    question = input("\nAsk: ")

    if question.lower() == "exit":
        break

    answer = faq.get_answer(question)

    if answer:
        print("\nAnswer:")
        print(answer)
    else:
        print("\nNo matching answer found.")
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama





def main():
    information = """ Elon Reeve Musk (* 28. Juni 1971 in Pretoria, Südafrika) ist ein südafrikanisch-kanadisch-US-amerikanischer Unternehmer und Milliardär. Er wurde als Gründer und technischer Leiter des PayPal-Vorgängers X.com und des Raumfahrtunternehmens SpaceX sowie als Leiter und Mitinhaber des Elektroautoherstellers Tesla bekannt. Darüber hinaus gründete er weitere Unternehmen und hält seit 2022 eine Mehrheitsbeteiligung an dem Mikrobloggingdienst X (vormals Twitter)."""
    summary_template = """ Gegeben der Text {information} über eine gewisse Person, möchte ich folgendes erhalten: 
        1. Eine kurze Zusammenfassung in maximal drei Sätzen. 
        2. Eine liste der zwei interessantesten Fakten über diese Person.
        3. Eine Antwort, wie die Person erfolgreich wurde und welche Charaktereigenschaften sie besaß. 
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    # llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    llm = ChatOllama(model="gpt-oss", temperature = 0)
    chain = summary_prompt_template | llm
    response = chain.invoke({"information": information})
    print(response.content)

if __name__ == "__main__":
    main()

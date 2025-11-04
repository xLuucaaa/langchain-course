from dotenv import load_dotenv
load_dotenv()
import os 

def main():
    print("Hello from langchain-course!")
    print(os.environ.get("TEST"))

if __name__ == "__main__":
    main()

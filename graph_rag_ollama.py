import networkx as nx
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 지식 그래프 정의 (이전 예제 재사용)
def create_knowledge_graph():
    kg = nx.Graph()
    kg.add_node("박지성", type="사람", role="개발자")
    kg.add_node("손흥민", type="사람", role="팀장")
    kg.add_node("프로젝트_알파", type="프로젝트", status="진행중")
    kg.add_node("파이썬", type="기술")
    kg.add_node("RAG", type="기술")
    kg.add_edge("박지성", "프로젝트_알파", relation="참여함")
    kg.add_edge("손흥민", "프로젝트_알파", relation="관리함")
    kg.add_edge("박지성", "파이썬", relation="사용가능")
    kg.add_edge("박지성", "RAG", relation="연구중")
    kg.add_edge("프로젝트_알파", "RAG", relation="핵심기술로_사용")
    return kg

# 2. 지식 그래프 기반 정보 검색 함수
def retrieve_graph_context(user_query: str, kg: nx.Graph) -> str:
    """
    사용자 질문에서 핵심 엔티티를 추출하고, 지식 그래프에서 해당 엔티티와
    연결된 관계 및 속성을 검색하여 LLM에 전달할 컨텍스트를 생성합니다.
    (현재는 단순한 키워드 매칭 방식입니다. 실제로는 LLM이나 NLP 모델이 엔티티 추출을 수행합니다.)
    """
    
    target_entity = None
    if "박지성" in user_query:
        target_entity = "박지성"
    elif "손흥민" in user_query:
        target_entity = "손흥민"
    elif "프로젝트_알파" in user_query:
        target_entity = "프로젝트_알파"
    elif "파이썬" in user_query:
        target_entity = "파이썬"
    elif "RAG" in user_query:
        target_entity = "RAG"

    if not target_entity or target_entity not in kg:
        return "사용자 질문과 관련된 지식 그래프 컨텍스트를 찾을 수 없습니다."

    context_lines = []
    
    # 중심 노드의 속성 정보 추가
    node_attrs = kg.nodes[target_entity]
    context_lines.append(f"중심 개체: {target_entity} (속성: {node_attrs})")
    
    # 연결된 관계 검색 (1-hop)
    for neighbor in kg.neighbors(target_entity):
        # 네트워크x 그래프는 기본적으로 무방향이므로, 양쪽 엣지를 확인
        relation = None
        if (target_entity, neighbor) in kg.edges:
            relation = kg.edges[target_entity, neighbor]['relation']
        elif (neighbor, target_entity) in kg.edges:
            relation = kg.edges[neighbor, target_entity]['relation']
        
        if relation:
            neighbor_attrs = kg.nodes[neighbor]
            context_lines.append(f"- '{target_entity}'은(는) '{neighbor}'와(과) '{relation}' 관계입니다. (대상 정보: {neighbor_attrs})")

    return "\n".join(context_lines)

def main():
    # 지식 그래프 로드
    kg = create_knowledge_graph()

    # Ollama LLM 초기화
    # --- 중요 ---
    # Ollama 서버가 로컬에서 실행 중이어야 합니다. (예: `ollama serve`)
    # 또한 `glm-5:cloud` 모델이 pull 되어 있어야 합니다. (예: `ollama pull glm-5:cloud`)
    print("Ollama LLM 초기화 중... (Ollama 서버와 glm-5:cloud 모델이 필요합니다)")
    llm = Ollama(model="glm-5:cloud")

    # 프롬프트 템플릿 정의
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "당신은 유용한 AI 어시스턴트입니다. 제공된 [지식 그래프 컨텍스트]를 사용하여 사용자의 질문에 정확하고 간결하게 답변하세요. 지식 그래프에 없는 정보는 추측하지 마십시오."),
            ("human", """
사용자 질문: {question}

### 지식 그래프 컨텍스트
{context}
"""),
        ]
    )

    # LangChain RAG 체인 생성
    # 'context' 부분은 retrieve_graph_context 함수를 통해 동적으로 생성됩니다.
    rag_chain = (
        {
            "context": lambda x: retrieve_graph_context(x["question"], kg),
            "question": lambda x: x["question"],
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    print("\n--- LangChain + Ollama Graph RAG 예제 시작 ---\n")

    # 예제 사용 1: 그래프에 있는 정보
    user_question_1 = "박지성은 어떤 프로젝트에서 무엇을 연구하고 있으며, 손흥민은 무엇을 관리하나요?"
    print(f"사용자 질문: {user_question_1}")
    print("LLM 답변:")
    response_1 = rag_chain.invoke({"question": user_question_1})
    print(response_1)
    print("\n" + "="*50 + "\n")

    # 예제 사용 2: 그래프에 있는 정보
    user_question_2 = "프로젝트_알파의 핵심 기술은 무엇인가요?"
    print(f"사용자 질문: {user_question_2}")
    print("LLM 답변:")
    response_2 = rag_chain.invoke({"question": user_question_2})
    print(response_2)
    print("\n" + "="*50 + "\n")

    # 예제 사용 3: 그래프에 없는 정보
    user_question_3 = "김민수는 무엇을 하고 있나요?"
    print(f"사용자 질문: {user_question_3}")
    print("LLM 답변:")
    response_3 = rag_chain.invoke({"question": user_question_3})
    print(response_3)
    print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()

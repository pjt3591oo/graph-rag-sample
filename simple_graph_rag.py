import networkx as nx

def main():
    # 1. 지식 그래프 생성 (Knowledge Graph Construction)
    # 실제로는 LLM이 문서를 읽고 이 그래프를 생성합니다.
    kg = nx.Graph()

    # 노드 추가 (Entity: 사람, 프로젝트, 기술 등)
    kg.add_node("박지성", type="사람", role="개발자")
    kg.add_node("손흥민", type="사람", role="팀장")
    kg.add_node("프로젝트_알파", type="프로젝트", status="진행중")
    kg.add_node("파이썬", type="기술")
    kg.add_node("RAG", type="기술")

    # 엣지 추가 (Relationship: 관계)
    kg.add_edge("박지성", "프로젝트_알파", relation="참여함")
    kg.add_edge("손흥민", "프로젝트_알파", relation="관리함")
    kg.add_edge("박지성", "파이썬", relation="사용가능")
    kg.add_edge("박지성", "RAG", relation="연구중")
    kg.add_edge("프로젝트_알파", "RAG", relation="핵심기술로_사용")

    print("=== 1. 지식 그래프 구축 완료 ===")
    print(f"노드 개수: {kg.number_of_nodes()}, 엣지 개수: {kg.number_of_edges()}")
    print("-" * 30)

    # 2. 사용자 질문 시뮬레이션
    user_query = "박지성은 어떤 프로젝트에서 무엇을 연구하고 있나요?"
    print(f"사용자 질문: \"{user_query}\"")
    
    # 질문에서 핵심 엔티티 추출 (실제로는 NLP/LLM 사용)
    target_entity = "박지성" 
    print(f"추출된 핵심 엔티티: {target_entity}")
    print("-" * 30)

    # 3. 그래프 검색 (Retrieval)
    # 핵심 엔티티와 직접 연결된 이웃 노드들을 가져옵니다 (1-hop 검색)
    context_lines = []
    
    if target_entity in kg:
        # 중심 노드의 속성 정보
        node_attrs = kg.nodes[target_entity]
        context_lines.append(f"중심 개체: {target_entity} ({node_attrs})")
        
        # 연결된 관계 검색
        for neighbor in kg.neighbors(target_entity):
            # 엣지(관계) 정보 가져오기
            relation = kg.edges[target_entity, neighbor]['relation']
            # 이웃 노드의 속성 정보 가져오기 (선택적)
            neighbor_attrs = kg.nodes[neighbor]
            
            # 문장 형태로 맥락 구성
            context = f"- {target_entity}은(는) '{neighbor}'와(과) '{relation}' 관계입니다. (대상 정보: {neighbor_attrs})"
            context_lines.append(context)
            
            # (심화) 만약 2-hop(친구의 친구)까지 찾고 싶다면 여기서 neighbor의 이웃을 또 찾습니다.

    # 4. LLM을 위한 프롬프트 구성 (Context Augmentation)
    # 그래프에서 찾은 구조화된 정보를 자연어로 풀어서 프롬프트에 넣습니다.
    augmented_context = "\n".join(context_lines)

    final_prompt = f"""
### 지시사항
아래 제공된 [지식 그래프 컨텍스트]를 바탕으로 사용자의 질문에 답변하세요. 
없는 내용은 지어내지 마세요.

### 사용자 질문
{user_query}

### 지식 그래프 컨텍스트
{augmented_context}
"""

    print("=== 4. LLM에게 전달될 최종 프롬프트 ===")
    print(final_prompt)

if __name__ == "__main__":
    main()

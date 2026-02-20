# Graph RAG Playground

이 프로젝트는 Graph RAG (Retrieval-Augmented Generation)의 핵심 개념을 이해하고 테스트하기 위한 간단한 실습 공간입니다.

VectorDB를 이용한 일반적인 RAG와 달리, Graph RAG는 데이터의 '관계'를 활용하여 더 정교하고 맥락적인 답변을 생성하는 데 목적이 있습니다. 이 저장소의 예제들은 지식 그래프(Knowledge Graph)를 구축하고, 이를 통해 LLM 프롬프트를 강화하는 과정을 보여줍니다.

## 프로젝트 구성

- **`simple_graph_rag.py`**:
  - `networkx` 라이브러리만을 사용하여 Graph RAG의 핵심 로직(검색 및 프롬프트 생성)을 시뮬레이션합니다.
  - 외부 API나 DB 없이 순수 파이썬으로 그래프 검색 원리를 이해하는 데 적합합니다.

- **`graph_rag_ollama.py`**:
  - `LangChain` 프레임워크와 로컬 LLM 구동기인 `Ollama`를 연동한 실용적인 예제입니다.
  - 로컬에서 구동되는 `glm-5:cloud` 모델을 사용하여, 그래프에서 검색된 컨텍스트를 바탕으로 실제 답변을 생성하는 과정을 보여줍니다.

- **`requirements.txt`**:
  - 프로젝트 실행에 필요한 파이썬 라이브러리 목록입니다.

## 지식 그래프 구조 (Mermaid)

본 예제에서 사용하는 데이터의 관계는 다음과 같습니다.

```mermaid
graph TD
    %% 노드 정의 (속성 포함)
    PJ["박지성<br/>(개발자)"]
    SH["손흥민<br/>(팀장)"]
    PA["프로젝트_알파<br/>(진행중)"]
    PY["파이썬"]
    RAG["RAG"]

    %% 관계 정의
    PJ -- 참여함 --> PA
    SH -- 관리함 --> PA
    PJ -- 사용가능 --> PY
    PJ -- 연구중 --> RAG
    PA -- 핵심기술로_사용 --> RAG
```

## 설치 및 실행 방법

### 1. 사전 준비

- Python 3.8 이상
- `venv` (가상 환경 사용을 권장합니다)
- [Ollama](https://ollama.com/) ( `graph_rag_ollama.py` 실행 시 필요)

### 2. 설치

```bash
# 1. (선택사항) 가상 환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate

# 2. 필요한 라이브러리 설치
pip install -r graph_rag_playground/requirements.txt
```

### 3. 예제 실행

#### 예제 1: Simple Graph RAG (개념 이해)

`networkx` 기반의 기본 원리 시뮬레이션을 실행합니다.

```bash
python graph_rag_playground/simple_graph_rag.py
```

#### 예제 2: LangChain + Ollama 연동 (실제 LLM 연동)

로컬 LLM을 사용하여 실제 답변을 생성합니다.

**실행 전, Ollama 서버와 모델이 준비되어야 합니다.**

```bash
# 터미널 1: Ollama 서버 실행
ollama serve

# 터미널 2: 사용할 모델 다운로드 (최초 1회)
ollama pull glm-5:cloud
```

**준비가 완료되면 스크립트를 실행합니다.**

```bash
python graph_rag_playground/graph_rag_ollama.py
```

스크립트는 미리 정의된 몇 가지 질문을 통해, 그래프에 정보가 있을 때와 없을 때 LLM이 어떻게 반응하는지 보여줍니다.

<div align="center">

# AutoMatch

**Assistente inteligente de recomendação automotiva**

Encontre seu próximo carro por meio de uma conversa em linguagem natural.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-101820?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-PLN-2563EB?style=for-the-badge)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

</div>

## Sobre o projeto

O **AutoMatch** é uma aplicação web de recomendação de veículos que combina processamento de linguagem natural (PLN), aprendizado de máquina e consultas a fontes externas para auxiliar usuários na descoberta de modelos automotivos.

O assistente interpreta mensagens em português, identifica a intenção do usuário e apresenta sugestões de acordo com categorias, características e modelos de veículos. A aplicação combina uma base de conhecimento local com integrações externas e um modelo de linguagem complementar.

Desenvolvido para a disciplina de **Inteligência Artificial e Machine Learning**, o projeto integra conceitos de classificação textual, sistemas de recomendação, APIs e desenvolvimento web full-stack.

## Funcionalidades

- Conversação em linguagem natural em português.
- Recomendações de SUVs, sedans, hatches e veículos elétricos.
- Sugestões de carros econômicos, baratos, potentes e completos.
- Consulta de marcas, modelos e características disponíveis na base de conhecimento.
- Contexto conversacional para solicitar outras recomendações e explorar modelos.
- Consulta ao dataset CarFit por meio da API de datasets do Hugging Face.
- Uso complementar de um modelo de linguagem quando aplicável.
- Interface responsiva com sugestões rápidas e navegação por categorias.
- Indicador de carregamento, tratamento de falhas e opção de tentar novamente.

## Como funciona

```mermaid
flowchart TD
    A[Mensagem do usuário] --> B[API Flask]
    B --> C[Normalização do texto]
    C --> D[Consulta de modelos e marcas]
    D --> E{Resposta encontrada?}
    E -->|Sim| H[Resposta]
    E -->|Não| F[Classificação de intenção e contexto]
    F --> G[Base local ou consulta externa]
    G --> I{Resposta disponível?}
    I -->|Sim| H
    I -->|Não, quando aplicável| J[LLM ou resposta padrão]
    J --> H
    H --> K[Interface do chatbot]
```

O fluxo acima é uma representação simplificada da lógica do assistente.

### Inteligência artificial

O classificador de intenções utiliza **Multinomial Naive Bayes**, implementado com Scikit-learn. O treinamento ocorre a partir de exemplos de frases associados a categorias de intenção.

- **Pré-processamento:** normalização de texto, tokenização e lematização com NLTK.
- **Vetorização:** transformação das frases em representações numéricas com `CountVectorizer`.
- **Classificação:** combinação de regras textuais e classificação probabilística.
- **Recomendação:** seleção de veículos a partir da intenção identificada e da base de conhecimento.
- **Contexto:** armazenamento temporário de intenções, modelos e recomendações anteriores.
- **Integrações:** consultas ao CarFit e uso complementar de LLM via Hugging Face.

## Tecnologias utilizadas

| Tecnologia | Finalidade |
| --- | --- |
| Python | Lógica da aplicação e inteligência artificial |
| Flask | Servidor web e endpoint de conversação |
| Scikit-learn | Vetorização e classificação de intenções |
| NLTK | Processamento de linguagem natural |
| NumPy e SciPy | Dependências computacionais do pipeline de ML |
| Requests | Comunicação com APIs externas |
| Hugging Face | Consulta de datasets e inferência de modelo de linguagem |
| JSON | Base local de informações automotivas |
| HTML5, CSS3 e JavaScript | Interface web e comunicação assíncrona |

## Estrutura do projeto

```text
Chatbot-Recomendacao-de-Carros/
├── chat/
│   ├── app.py                 # Aplicação Flask
│   ├── chatBot.py             # Módulo de chatbot
│   ├── chatbot/
│   │   ├── core/              # Motor de conversação e contexto
│   │   ├── data/              # Veículos, intenções e respostas
│   │   ├── nlp/               # Pré-processamento e classificação
│   │   └── services/          # Recomendações e integrações externas
│   ├── static/
│   │   ├── script.js          # Interações da interface
│   │   └── style.css          # Identidade visual
│   └── templates/
│       └── index.html         # Interface do chatbot
├── requirements.txt
└── README.md
```

## Como executar localmente

### Pré-requisitos

- Python 3.11 (recomendado para as versões fixadas das dependências)
- Git
- Internet para baixar dependências, recursos NLTK e consultar serviços externos

Clone o repositório:

```bash
git clone https://github.com/Re-Rodrigues/Chatbot-Recomendacao-de-Carros.git
cd Chatbot-Recomendacao-de-Carros
```

Crie um ambiente virtual (Windows):

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

Instale as dependências e os recursos de linguagem:

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

### Variáveis de ambiente

| Variável | Descrição |
| --- | --- |
| `HF_TOKEN` | Token do Hugging Face, necessário para a integração de inferência do LLM |
| `HF_LLM_MODEL` | Modelo de linguagem; padrão no código: `google/flan-t5-small` |

Para configurar no PowerShell:

```powershell
$env:HF_TOKEN = "seu_token"
```

No Linux ou macOS:

```bash
export HF_TOKEN="seu_token"
```

Nunca publique tokens no repositório. A base local pode ser utilizada sem token; os recursos externos dependem da disponibilidade e das permissões dos serviços. A compatibilidade do modelo com a API de inferência deve ser verificada.

### Iniciar a aplicação

```bash
python chat/app.py
```

Acesse **http://127.0.0.1:5000** no navegador.

## Autores

- Augusto Cézar de Almeida Pinto
- Gabriel Mazilao Ferreira da Silva
- [Renan Rodrigues da Silva](https://github.com/Re-Rodrigues)

---

<div align="center">

Projeto acadêmico de Inteligência Artificial e Machine Learning.

**AutoMatch — encontre seu próximo carro.**

</div>

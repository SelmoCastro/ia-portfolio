# ══════════════════════════════════════════════════════
# classificador.py - Lição 1
# ══════════════════════════════════════════════════════

# 1. IMPORTAÇÕES - Pegando as ferramentas que vamos usar
from openai import OpenAI          # Cliente de API de LLM
from pydantic import BaseModel     # Pra validar JSON em objetos Python
from dotenv import load_dotenv     # Pra ler variáveis do arquivo .env
import os                          # Pra acessar variáveis do sistema

# 2. CARREGAR A CHAVE DO .ENV
load_dotenv()  # Lê o arquivo .env e carrega as variáveis
api_key = os.getenv("OPENROUTER_API_KEY")  # Pega a variável específica

if not api_key:
    raise ValueError("OPENROUTER_API_KEY não encontrada no .env")

# 3. CRIAR O CLIENTE OPENAI (apontando pro OpenRouter)
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",  # Endereço do OpenRouter
    api_key=api_key                            # Sua chave (vem do .env)
)

# 4. DEFINIR O FORMATO DA RESPOSTA
class Sentimento(BaseModel):
    """Envelope que valida o JSON que vem do LLM"""
    polaridade: str   # "positivo" | "neutro" | "negativo"
    confianca: float  # 0.0 a 1.0

# 5. FUNÇÃO QUE CHAMA O LLM
def classificar(texto: str) -> Sentimento:
    """Recebe um texto, retorna o sentimento classificado"""

    # Monta a conversa com o modelo
    response = client.chat.completions.create(
        model="google/gemini-2.5-flash",
        messages=[
            {
                "role": "system",
                "content": "Você classifica sentimento em português. "
                           "Responda APENAS JSON: "
                           '{"polaridade": "positivo|neutro|negativo", '
                           '"confianca": 0.0-1.0}'
            },
            {
                "role": "user",
                "content": f"Frase: '{texto}'"
            }
        ],
        response_format={"type": "json_object"},  # Força JSON
        temperature=0.0                               # Sem criatividade
    )

    # Extrai o texto JSON da resposta
    json_texto = response.choices[0].message.content

    # Valida o JSON e retorna como objeto Sentimento
    return Sentimento.model_validate_json(json_texto)

# 6. TESTAR COM 3 FRASES
frases = [
    "Adoro esse produto, mudou minha vida!",
    "Odiei, a entrega atrasou demais",
    "É um documento comum, sem nada demais"
]

# Cabeçalho da tabela
print(f"{'FRASE':<45} | {'POLARIDADE':<12} | {'CONFIANÇA'}")
print("-" * 75)

# Loop principal
for frase in frases:
    resultado = classificar(frase)
    print(f"{frase[:43]:<45} | {resultado.polaridade:<12} | {resultado.confianca:.2f}")

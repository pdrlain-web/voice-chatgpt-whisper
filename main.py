import openai
from gtts import gTTS
import os
import tempfile

# Configuração da API Key da OpenAI
# Substitua pela sua chave ou configure como variável de ambiente
openai.api_key = os.getenv("OPENAI_API_KEY", "sua-api-key-aqui")


def speech_to_text(audio_file_path):
    """
    Converte áudio em texto usando o Whisper da OpenAI.
    
    Args:
        audio_file_path: Caminho do arquivo de áudio
    
    Returns:
        Texto transcrito do áudio
    """
    with open(audio_file_path, "rb") as audio_file:
        transcript = openai.Audio.transcribe(
            model="whisper-1",
            file=audio_file,
            language="pt"  # Pode alterar para outros idiomas
        )
    return transcript["text"]


def chat_with_gpt(user_message, conversation_history=None):
    """
    Envia mensagem para o ChatGPT e retorna a resposta.
    
    Args:
        user_message: Mensagem do usuário
        conversation_history: Histórico da conversa (opcional)
    
    Returns:
        Resposta do ChatGPT
    """
    if conversation_history is None:
        conversation_history = []
    
    conversation_history.append({
        "role": "user",
        "content": user_message
    })
    
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Você é um assistente útil e responde em português."}
        ] + conversation_history
    )
    
    assistant_message = response["choices"][0]["message"]["content"]
    
    conversation_history.append({
        "role": "assistant",
        "content": assistant_message
    })
    
    return assistant_message, conversation_history


def text_to_speech(text, output_path="resposta.mp3", lang="pt"):
    """
    Converte texto em áudio usando Google Text-to-Speech.
    
    Args:
        text: Texto para converter em áudio
        output_path: Caminho do arquivo de saída
        lang: Idioma da síntese de voz
    
    Returns:
        Caminho do arquivo de áudio gerado
    """
    tts = gTTS(text=text, lang=lang)
    tts.save(output_path)
    return output_path


def voice_conversation(audio_input_path):
    """
    Fluxo completo: Áudio → Texto → ChatGPT → Áudio de resposta
    
    Args:
        audio_input_path: Caminho do arquivo de áudio com a pergunta
    
    Returns:
        Tuple com (texto transcrito, resposta do GPT, caminho do áudio de resposta)
    """
    # 1. Speech-to-Text (Whisper)
    print("🎤 Transcrevendo áudio...")
    texto_usuario = speech_to_text(audio_input_path)
    print(f"📝 Você disse: {texto_usuario}")
    
    # 2. ChatGPT
    print("🤖 Processando com ChatGPT...")
    resposta_gpt, _ = chat_with_gpt(texto_usuario)
    print(f"💬 Resposta: {resposta_gpt}")
    
    # 3. Text-to-Speech (gTTS)
    print("🔊 Gerando áudio da resposta...")
    audio_output = text_to_speech(resposta_gpt)
    print(f"✅ Áudio salvo em: {audio_output}")
    
    return texto_usuario, resposta_gpt, audio_output


# Exemplo de uso via terminal (modo texto para teste)
if __name__ == "__main__":
    print("=" * 50)
    print("🎙️  ASSISTENTE DE VOZ COM CHATGPT")
    print("=" * 50)
    print("\nModo de teste (texto):")
    print("Digite 'sair' para encerrar\n")
    
    historico = []
    
    while True:
        pergunta = input("Você: ")
        
        if pergunta.lower() == "sair":
            print("Até logo! 👋")
            break
        
        resposta, historico = chat_with_gpt(pergunta, historico)
        print(f"ChatGPT: {resposta}\n")
        
        # Gera áudio da resposta
        audio_path = text_to_speech(resposta)
        print(f"[Áudio salvo em: {audio_path}]\n")

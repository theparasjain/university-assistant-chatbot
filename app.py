import gradio as gr
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load CSV
faq_df = pd.read_csv("university_faq.csv")

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(faq_df["question"])

# 🌍 Multi-language Translation Dictionary
translation_dict = {

    "Hindi": {
        "The university offers BTech MTech MBA and PhD programs.": "विश्वविद्यालय BTech, MTech, MBA और PhD प्रोग्राम प्रदान करता है।",
        "Admissions are based on entrance exams and merit lists.": "प्रवेश परीक्षा और मेरिट सूची के आधार पर एडमिशन होता है।",
        "The fee structure varies by program and is available on the university website.": "फीस संरचना प्रोग्राम के अनुसार अलग-अलग होती है और वेबसाइट पर उपलब्ध है।",
        "Yes separate hostel facilities are available for boys and girls.": "हाँ, लड़कों और लड़कियों के लिए अलग हॉस्टल सुविधा उपलब्ध है।",
        "The university campus is located in New Delhi.": "विश्वविद्यालय का कैंपस नई दिल्ली में स्थित है।",
        "Office timings are from 9 AM to 5 PM on working days.": "ऑफिस का समय कार्य दिवसों में सुबह 9 बजे से शाम 5 बजे तक है।",
        "You can apply online through the official admission portal.": "आप आधिकारिक एडमिशन पोर्टल के माध्यम से ऑनलाइन आवेदन कर सकते हैं।",
        "Yes merit-based and need-based scholarships are available.": "हाँ, मेरिट और आवश्यकता आधारित छात्रवृत्ति उपलब्ध है।",
        "The exam pattern depends on the course and semester.": "परीक्षा पैटर्न कोर्स और सेमेस्टर पर निर्भर करता है।",
        "You can contact the administration via email or phone.": "आप ईमेल या फोन के माध्यम से प्रशासन से संपर्क कर सकते हैं।",
        "Yes the university has a well-equipped central library.": "हाँ, विश्वविद्यालय में एक अच्छी तरह सुसज्जित केंद्रीय पुस्तकालय है।",
        "Yes placement assistance is provided to final-year students.": "हाँ, अंतिम वर्ष के छात्रों को प्लेसमेंट सहायता प्रदान की जाती है।",
        "Internships are mandatory for selected programs.": "कुछ चयनित प्रोग्राम्स के लिए इंटर्नशिप अनिवार्य है।",
        "Yes bus and transport facilities are available.": "हाँ, बस और परिवहन सुविधा उपलब्ध है।",
        "Required documents include mark sheets ID proof and photographs.": "आवश्यक दस्तावेजों में मार्कशीट, पहचान पत्र और फोटो शामिल हैं।"
    },

    "Punjabi": {
        "The university offers BTech MTech MBA and PhD programs.": "ਯੂਨੀਵਰਸਿਟੀ BTech, MTech, MBA ਅਤੇ PhD ਪ੍ਰੋਗਰਾਮ ਪ੍ਰਦਾਨ ਕਰਦੀ ਹੈ।",
        "Admissions are based on entrance exams and merit lists.": "ਦਾਖਲਾ ਪ੍ਰਵੇਸ਼ ਪਰੀਖਿਆ ਅਤੇ ਮੇਰਿਟ ਲਿਸਟ ਦੇ ਆਧਾਰ 'ਤੇ ਹੁੰਦਾ ਹੈ।",
        "The fee structure varies by program and is available on the university website.": "ਫੀਸ ਸੰਰਚਨਾ ਪ੍ਰੋਗਰਾਮ ਅਨੁਸਾਰ ਵੱਖ-ਵੱਖ ਹੁੰਦੀ ਹੈ ਅਤੇ ਵੈਬਸਾਈਟ 'ਤੇ ਉਪਲਬਧ ਹੈ।",
        "Yes separate hostel facilities are available for boys and girls.": "ਹਾਂ, ਮੁੰਡਿਆਂ ਅਤੇ ਕੁੜੀਆਂ ਲਈ ਵੱਖਰਾ ਹੋਸਟਲ ਉਪਲਬਧ ਹੈ।",
        "The university campus is located in New Delhi.": "ਯੂਨੀਵਰਸਿਟੀ ਕੈਂਪਸ ਨਵੀਂ ਦਿੱਲੀ ਵਿੱਚ ਸਥਿਤ ਹੈ।",
        "Office timings are from 9 AM to 5 PM on working days.": "ਦਫ਼ਤਰ ਦਾ ਸਮਾਂ ਸਵੇਰੇ 9 ਤੋਂ ਸ਼ਾਮ 5 ਵਜੇ ਤੱਕ ਹੈ।",
        "You can apply online through the official admission portal.": "ਤੁਸੀਂ ਆਧਿਕਾਰਿਕ ਐਡਮਿਸ਼ਨ ਪੋਰਟਲ ਰਾਹੀਂ ਆਨਲਾਈਨ ਅਰਜ਼ੀ ਦੇ ਸਕਦੇ ਹੋ।",
        "Yes merit-based and need-based scholarships are available.": "ਹਾਂ, ਮੇਰਿਟ ਅਤੇ ਲੋੜ ਅਧਾਰਿਤ ਸਕਾਲਰਸ਼ਿਪ ਉਪਲਬਧ ਹਨ।",
        "The exam pattern depends on the course and semester.": "ਪਰੀਖਿਆ ਪੈਟਰਨ ਕੋਰਸ ਅਤੇ ਸੈਮੈਸਟਰ 'ਤੇ ਨਿਰਭਰ ਕਰਦਾ ਹੈ।",
        "You can contact the administration via email or phone.": "ਤੁਸੀਂ ਪ੍ਰਸ਼ਾਸਨ ਨਾਲ ਈਮੇਲ ਜਾਂ ਫੋਨ ਰਾਹੀਂ ਸੰਪਰਕ ਕਰ ਸਕਦੇ ਹੋ।",
        "Yes the university has a well-equipped central library.": "ਹਾਂ, ਯੂਨੀਵਰਸਿਟੀ ਵਿੱਚ ਇਕ ਚੰਗੀ ਤਰ੍ਹਾਂ ਸਜੀ ਹੋਈ ਕੇਂਦਰੀ ਲਾਇਬ੍ਰੇਰੀ ਹੈ।",
        "Yes placement assistance is provided to final-year students.": "ਹਾਂ, ਆਖਰੀ ਸਾਲ ਦੇ ਵਿਦਿਆਰਥੀਆਂ ਨੂੰ ਪਲੇਸਮੈਂਟ ਸਹਾਇਤਾ ਮਿਲਦੀ ਹੈ।",
        "Internships are mandatory for selected programs.": "ਕੁਝ ਚੁਣਿੰਦੇ ਪ੍ਰੋਗਰਾਮਾਂ ਲਈ ਇੰਟਰਨਸ਼ਿਪ ਲਾਜ਼ਮੀ ਹੈ।",
        "Yes bus and transport facilities are available.": "ਹਾਂ, ਬੱਸ ਅਤੇ ਆਵਾਜਾਈ ਸਹੂਲਤ ਉਪਲਬਧ ਹੈ।",
        "Required documents include mark sheets ID proof and photographs.": "ਜ਼ਰੂਰੀ ਦਸਤਾਵੇਜ਼ਾਂ ਵਿੱਚ ਮਾਰਕਸ਼ੀਟ, ਆਈਡੀ ਪ੍ਰੂਫ ਅਤੇ ਫੋਟੋ ਸ਼ਾਮਲ ਹਨ।"
    },

    "French": {
        "The university offers BTech MTech MBA and PhD programs.": "L'université propose des programmes BTech, MTech, MBA et PhD.",
        "Admissions are based on entrance exams and merit lists.": "Les admissions sont basées sur des examens d'entrée et des listes de mérite.",
        "The fee structure varies by program and is available on the university website.": "La structure des frais varie selon le programme et est disponible sur le site web.",
        "Yes separate hostel facilities are available for boys and girls.": "Oui, des installations d'hébergement séparées sont disponibles pour les garçons et les filles.",
        "The university campus is located in New Delhi.": "Le campus universitaire est situé à New Delhi.",
        "Office timings are from 9 AM to 5 PM on working days.": "Les horaires de bureau sont de 9h à 17h les jours ouvrables.",
        "You can apply online through the official admission portal.": "Vous pouvez postuler en ligne via le portail officiel d'admission.",
        "Yes merit-based and need-based scholarships are available.": "Oui, des bourses basées sur le mérite et les besoins sont disponibles.",
        "The exam pattern depends on the course and semester.": "Le format des examens dépend du cours et du semestre.",
        "You can contact the administration via email or phone.": "Vous pouvez contacter l'administration par e-mail ou téléphone.",
        "Yes the university has a well-equipped central library.": "Oui, l'université dispose d'une bibliothèque centrale bien équipée.",
        "Yes placement assistance is provided to final-year students.": "Oui, une aide au placement est fournie aux étudiants de dernière année.",
        "Internships are mandatory for selected programs.": "Les stages sont obligatoires pour certains programmes.",
        "Yes bus and transport facilities are available.": "Oui, des services de bus et de transport sont disponibles.",
        "Required documents include mark sheets ID proof and photographs.": "Les documents requis comprennent les relevés de notes, une pièce d'identité et des photographies."
    }
}

# Chatbot Logic
def chatbot(user_input, language):
    user_tfidf = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_tfidf, tfidf_matrix)
    index = similarity.argmax()
    answer = faq_df.iloc[index]["answer"]

    if language == "English":
        return answer

    return translation_dict.get(language, {}).get(answer, "Translation not available.")

# UI
with gr.Blocks(theme=gr.themes.Default()) as demo:

    gr.Markdown("# 🎓 University FAQ Chatbot (Multilingual)")

    language = gr.Radio(
        ["English", "Hindi", "Punjabi", "French"],
        value="English",
        label="Select Language"
    )

    user_input = gr.Textbox(label="Ask your question")

    output = gr.Textbox(label="Answer")

    submit_btn = gr.Button("Submit")

    gr.Examples(
        examples=faq_df["question"].tolist(),
        inputs=user_input
    )

    submit_btn.click(chatbot, inputs=[user_input, language], outputs=output)

demo.launch(share=True)
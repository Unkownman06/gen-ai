
# Offline Multilingual Question Answering System
# Topic: Irrigation of Sugarcane Crop

def detect_language(question):
    q = question.lower()

    marathi_words = [
        "ऊस", "पाणी", "कधी", "किती", "पाहिजे",
        "ठिबक", "सिंचन", "शेतात"
    ]

    hindi_words = [
        "गन्ना", "पानी", "कब", "कितना", "चाहिए",
        "सिंचाई", "खेत", "फसल"
    ]

    if any(word in q for word in marathi_words):
        return "marathi"

    if any(word in q for word in hindi_words):
        return "hindi"

    return "english"


# Predefined Knowledge Base
knowledge_base = [

    {
        "keywords": [
            "water requirement", "water needed",
            "how much water", "पानी की आवश्यकता",
            "कितना पानी", "पाण्याची गरज",
            "किती पाणी"
        ],
        "english": "Sugarcane requires a substantial amount of water. "
                   "The total requirement depends on soil, climate, "
                   "crop duration and irrigation method.",

        "hindi": "गन्ने की फसल को पर्याप्त पानी की आवश्यकता होती है। "
                 "पानी की मात्रा मिट्टी, जलवायु और सिंचाई पद्धति पर निर्भर करती है।",

        "marathi": "ऊस पिकाला पुरेशा पाण्याची आवश्यकता असते. "
                   "पाण्याची गरज माती, हवामान आणि सिंचन पद्धतीवर अवलंबून असते।"
    },

    {
        "keywords": [
            "irrigation method", "methods of irrigation",
            "types of irrigation", "सिंचाई के तरीके",
            "सिंचाई विधि", "सिंचन पद्धती",
            "सिंचनाचे प्रकार"
        ],
        "english": "The main irrigation methods for sugarcane are "
                   "drip irrigation, furrow irrigation and sprinkler irrigation.",

        "hindi": "गन्ने की सिंचाई के मुख्य तरीके ड्रिप सिंचाई, "
                 "नाली सिंचाई और स्प्रिंकलर सिंचाई हैं।",

        "marathi": "उसासाठी ठिबक सिंचन, सरी सिंचन आणि तुषार सिंचन "
                   "या मुख्य सिंचन पद्धती आहेत."
    },

    {
        "keywords": [
            "drip irrigation", "drip method",
            "ड्रिप सिंचाई", "टपक सिंचन",
            "ठिबक सिंचन"
        ],
        "english": "Drip irrigation supplies water directly near the plant roots. "
                   "It helps reduce water wastage and maintains soil moisture.",

        "hindi": "ड्रिप सिंचाई में पानी सीधे पौधों की जड़ों के पास दिया जाता है। "
                 "इससे पानी की बचत होती है।",

        "marathi": "ठिबक सिंचनामध्ये पाणी थेट झाडांच्या मुळांजवळ दिले जाते. "
                   "यामुळे पाण्याची बचत होते."
    },

    {
        "keywords": [
            "when to irrigate", "irrigation frequency",
            "watering frequency", "कब पानी देना",
            "सिंचाई कब", "पाणी कधी द्यावे",
            "किती वेळा पाणी"
        ],
        "english": "Irrigation frequency depends on soil type, weather "
                   "and crop growth stage. Check soil moisture regularly "
                   "and irrigate when required.",

        "hindi": "सिंचाई की आवृत्ति मिट्टी, मौसम और फसल की अवस्था पर निर्भर करती है। "
                 "मिट्टी की नमी देखकर आवश्यकतानुसार पानी दें।",

        "marathi": "सिंचनाची वारंवारता मातीचा प्रकार, हवामान आणि पिकाच्या "
                   "वाढीच्या अवस्थेवर अवलंबून असते. मातीतील ओलावा तपासून पाणी द्यावे."
    },

    {
        "keywords": [
            "critical stages", "important stages",
            "growth stages", "महत्वपूर्ण अवस्था",
            "महत्वपूर्ण चरण", "महत्त्वाच्या अवस्था",
            "वाढीच्या अवस्था"
        ],
        "english": "Germination, tillering and grand growth are important "
                   "stages for maintaining adequate soil moisture in sugarcane.",

        "hindi": "अंकुरण, कल्ले निकलने और तेजी से बढ़ने की अवस्था में "
                 "गन्ने को पर्याप्त नमी की आवश्यकता होती है।",

        "marathi": "उगवण, फुटवे येणे आणि जोमदार वाढ या अवस्थांमध्ये "
                   "उसाला पुरेसा ओलावा आवश्यक असतो."
    },

    {
        "keywords": [
            "waterlogging", "excess water",
            "too much water", "जलभराव",
            "अधिक पानी", "जास्त पाणी",
            "पाणी साचणे"
        ],
        "english": "Excess water can damage sugarcane roots and affect crop growth. "
                   "Maintain proper field drainage.",

        "hindi": "खेत में अधिक पानी जमा होने से गन्ने की जड़ों और फसल की वृद्धि "
                 "पर बुरा प्रभाव पड़ सकता है। उचित जल निकासी रखें।",

        "marathi": "शेतात जास्त पाणी साचल्यास उसाच्या मुळांना आणि वाढीला "
                   "नुकसान होऊ शकते. योग्य निचऱ्याची व्यवस्था ठेवा."
    },

    {
        "keywords": [
            "benefits of irrigation", "why irrigation",
            "सिंचाई के फायदे", "पानी देने के फायदे",
            "सिंचनाचे फायदे", "पाण्याचे फायदे"
        ],
        "english": "Proper irrigation supports healthy growth, nutrient uptake "
                   "and better sugarcane production.",

        "hindi": "उचित सिंचाई से गन्ने की अच्छी वृद्धि, पोषक तत्वों का अवशोषण "
                 "और बेहतर उत्पादन में मदद मिलती है।",

        "marathi": "योग्य सिंचनामुळे उसाची चांगली वाढ, अन्नद्रव्यांचे शोषण "
                   "आणि उत्पादन सुधारण्यास मदत होते."
    }
]


# Search for an answer
def get_answer(question):

    language = detect_language(question)
    q = question.lower()

    for item in knowledge_base:

        for keyword in item["keywords"]:

            if keyword.lower() in q:
                return item[language]

    if language == "hindi":
        return "क्षमा करें! इस प्रश्न का उत्तर मेरे ज्ञान आधार में उपलब्ध नहीं है।"

    elif language == "marathi":
        return "माफ करा! या प्रश्नाचे उत्तर माझ्या ज्ञानकोशात उपलब्ध नाही."

    else:
        return "Sorry! I could not find an answer in my knowledge base."


# Main Program
print("=" * 55)
print(" SUGARCANE IRRIGATION - MULTILINGUAL QA SYSTEM")
print("=" * 55)

print("\nLanguages: English | Hindi | Marathi")
print("Type 'exit' to close the application.")

while True:

    question = input("\nEnter your question: ")

    if question.lower().strip() == "exit":
        print("Thank you for using Sugarcane QA System!")
        break

    answer = get_answer(question)

    print("\nAnswer:")
    print(answer)

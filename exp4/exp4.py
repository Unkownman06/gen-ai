
# Experiment 4
# Zero-Shot Prompting for Urine Test Strip Reader
# Using Colorimetry

# Predefined knowledge base
urine_data = {
    "glucose": {
        "negative": "Blue",
        "trace": "Green",
        "positive": "Brown"
    },
    "protein": {
        "negative": "Yellow",
        "trace": "Yellow-Green",
        "positive": "Green"
    },
    "ketones": {
        "negative": "Beige",
        "trace": "Pink",
        "positive": "Purple"
    },
    "blood": {
        "negative": "Yellow",
        "trace": "Green",
        "positive": "Dark Green"
    },
    "ph": {
        "acidic": "Orange",
        "neutral": "Yellow-Green",
        "alkaline": "Blue"
    },
    "nitrite": {
        "negative": "White",
        "positive": "Pink"
    },
    "leukocytes": {
        "negative": "Beige",
        "positive": "Purple"
    }
}

# Zero-shot prompt
prompt = """
You are a urine test strip interpretation assistant.
Identify the urine test parameter and its colour.
Use the predefined knowledge base to explain the result.
Do not diagnose any disease.
"""

def interpret_question(question):

    question = question.lower()

    parameter = None

    # Identify test parameter
    for key in urine_data:
        if key in question:
            parameter = key
            break

    if parameter is None:
        return "Parameter not recognized. Try glucose, protein, ketones, blood, pH, nitrite or leukocytes."

    # Find matching colour
    for result, color in urine_data[parameter].items():

        if color.lower() in question:
            return (
                f"\nTest Parameter: {parameter.upper()}"
                f"\nObserved Colour: {color}"
                f"\nPossible Interpretation: {result.upper()}"
                
            )

    # Display available colour information
    response = f"\nParameter: {parameter.upper()}\n"
    response += "Available colour interpretations:\n"

    for result, color in urine_data[parameter].items():
        response += f"{color} -> {result}\n"

    return response


# Main program
print("======================================")
print(" URINE TEST STRIP READER")
print(" ZERO-SHOT PROMPTING")
print("======================================")

print("\nPrompt:")
print(prompt)

while True:

    question = input(
        "\nAsk a question (or type exit): "
    )

    if question.lower() == "exit":
        print("Program terminated.")
        break

    answer = interpret_question(question)

    print("\nAI Assistant Response:")
    print(answer)

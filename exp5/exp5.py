
# Experiment 5: One-Shot Prompting for Heatwave Monitoring

# One-Shot Example
example_question = "What is a heatwave?"
example_answer = (
    "A heatwave is a period of unusually high temperature "
    "that can affect human health, agriculture and the environment."
)

print("========================================")
print("   HEATWAVE MONITORING SYSTEM")
print("========================================")

print("\nOne-Shot Example:")
print("Question:", example_question)
print("Answer:", example_answer)

print("\nThe system is ready to answer your questions.")

while True:
    question = input("\nEnter your question (or type exit): ").lower()

    if question == "exit":
        print("Thank you for using Heatwave Monitoring System!")
        break

    elif "monitor" in question or "temperature" in question:
        print("Answer: Heatwave monitoring involves regularly "
              "checking temperature, humidity and weather conditions.")

    elif "predict" in question or "prediction" in question:
        print("Answer: Heatwave prediction uses weather data, "
              "temperature trends and atmospheric conditions "
              "to estimate possible heatwaves.")

    elif "warning" in question or "early warning" in question:
        print("Answer: Early warnings inform people about "
              "extreme heat in advance so they can take precautions.")

    elif "effect" in question or "impact" in question:
        print("Answer: Heatwaves can cause dehydration, heat-related "
              "illnesses, crop damage and water shortages.")

    elif "precaution" in question or "safety" in question:
        print("Answer: Drink sufficient water, avoid strenuous outdoor "
              "activities during peak heat, wear light clothing "
              "and stay in cool places.")

    elif "temperature" in question or "risk" in question:
        print("Answer: Heatwave risk depends on temperature, "
              "humidity, duration and local weather conditions.")

    else:
        print("Answer: Please ask a question related to heatwave "
              "monitoring, prediction, effects or early warning.")

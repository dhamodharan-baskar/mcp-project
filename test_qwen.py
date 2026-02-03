"""
Simple script to run Qwen model locally
Perfect for beginners with no AI/Python experience
"""

# Import the libraries we need
from transformers import AutoModelForCausalLM, AutoTokenizer

# Step 1: Choose which Qwen model to use
# Qwen2.5-0.5B is small and fast - good for testing
# You can change this to other models like "Qwen/Qwen2.5-1.5B" or "Qwen/Qwen2.5-7B"
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

print("Loading the Qwen model... This may take a few minutes the first time.")
print(f"Model: {model_name}")

# Step 2: Load the tokenizer (converts text to numbers the model understands)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 3: Load the actual AI model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",  # Automatically uses GPU if available, otherwise CPU
    trust_remote_code=True  # Required for Qwen models
)

print("Model loaded successfully!")
print("-" * 50)

# Step 4: Function to chat with the model
def chat_with_qwen(prompt):
    """
    Send a message to Qwen and get a response
    
    prompt: Your question or message (string)
    """
    # Prepare the message in the format Qwen expects
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # Convert messages to the format the model needs
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # Convert text to model inputs
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # Generate response
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,  # Maximum length of response
        temperature=0.7,  # Controls randomness (0.0 = deterministic, 1.0 = very random)
    )
    
    # Remove the input part and decode the response
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return response


# Step 5: Test the model
if __name__ == "__main__":
    print("Qwen Model Test - Type 'quit' to exit")
    print("-" * 50)
    
    # Simple test question
    test_prompt = "What is artificial intelligence in simple terms?"
    print(f"\nTest Question: {test_prompt}")
    response = chat_with_qwen(test_prompt)
    print(f"Qwen's Response: {response}")
    print("-" * 50)
    
    # Interactive chat loop
    print("\nNow you can ask your own questions!")
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
            
        if not user_input:
            continue
            
        response = chat_with_qwen(user_input)
        print(f"\nQwen: {response}")
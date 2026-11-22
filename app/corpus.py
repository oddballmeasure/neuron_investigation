"""A small, deliberately diverse corpus used to build the "neuron atlas".

Every snippet is run through Gemma once. For each of the ~737k MLP neurons we
remember which tokens (across all snippets) made it fire the hardest. Those
"top activating examples" are the single most useful clue to what a neuron does.

The snippets cover many domains on purpose: neurons tend to specialise, and you
can only discover a neuron about, say, Python indentation or French verbs if the
corpus contains some.  Add your own lines here (or from the UI) and rebuild.
"""

CORPUS = [
    # --- everyday English / narrative ---
    "The cat curled up on the warm windowsill and fell asleep in the afternoon sun.",
    "She opened the door slowly, unsure of what she would find on the other side.",
    "After the storm passed, the children ran outside to splash in the puddles.",
    "He forgot his umbrella again, so by the time he reached the office he was soaked.",
    "My grandmother used to bake bread every Sunday morning before church.",
    "The train was delayed by forty minutes because of a signal failure near the station.",
    "They argued for hours about where to go on vacation and finally chose the mountains.",
    "Once upon a time, in a kingdom by the sea, there lived a lonely lighthouse keeper.",
    "The detective examined the muddy footprints and frowned.",
    "I can't believe it's already December; this year went by so fast.",
    # --- emotion / sentiment ---
    "I am absolutely thrilled to announce that we won the championship!",
    "This is the worst customer service I have ever experienced. Truly awful.",
    "She felt a wave of grief when she saw the empty chair at the table.",
    "Honestly, the movie was fine. Not great, not terrible, just fine.",
    "He was furious, slamming the door so hard the pictures rattled on the wall.",
    "Thank you so much for your kindness, it means the world to me.",
    "I'm so nervous about the interview tomorrow that I can't sleep.",
    # --- science ---
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
    "The mitochondria is often called the powerhouse of the cell because it produces ATP.",
    "Black holes form when massive stars collapse under their own gravity.",
    "DNA is made of four bases: adenine, thymine, guanine, and cytosine.",
    "Water boils at 100 degrees Celsius at sea level.",
    "The speed of light in a vacuum is about 299,792 kilometres per second.",
    "Vaccines train the immune system to recognize specific pathogens.",
    "Plate tectonics explains why earthquakes cluster along certain boundaries.",
    # --- math / numbers ---
    "2 + 2 = 4, and 7 * 8 = 56.",
    "The derivative of x^2 is 2x, and the integral of 1/x is ln|x| + C.",
    "If a triangle has sides 3, 4 and 5, then it is a right triangle.",
    "Prime numbers less than twenty are 2, 3, 5, 7, 11, 13, 17 and 19.",
    "The probability of rolling two sixes with a pair of dice is 1/36.",
    "Solve for x: 3x - 7 = 11, so x = 6.",
    "1, 1, 2, 3, 5, 8, 13, 21, 34 is the Fibonacci sequence.",
    "The meeting is at 3:45 pm on 12/07/2024 in room 204.",
    "Revenue grew 18% year over year to $4.2 billion.",
    # --- code ---
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)",
    "for (let i = 0; i < items.length; i++) {\n  console.log(items[i]);\n}",
    "SELECT name, email FROM users WHERE created_at > '2023-01-01' ORDER BY name;",
    "import numpy as np\narr = np.zeros((3, 4))\nprint(arr.shape)",
    "<div class=\"container\"><h1>Hello, world!</h1></div>",
    "git commit -m \"Fix null pointer exception in login handler\"",
    "public static void main(String[] args) { System.out.println(\"Hi\"); }",
    "try:\n    result = risky()\nexcept ValueError as e:\n    print(f\"error: {e}\")",
    "{\"name\": \"Alice\", \"age\": 30, \"tags\": [\"admin\", \"editor\"]}",
    # --- other languages ---
    "Le chat est sur la table et le chien dort dans le jardin.",
    "Je voudrais un café, s'il vous plaît.",
    "El perro corre por el parque todas las mañanas.",
    "¿Dónde está la biblioteca? Necesito estudiar para el examen.",
    "Der Zug fährt um acht Uhr vom Hauptbahnhof ab.",
    "Ich habe keine Ahnung, was du meinst.",
    "東京は日本の首都です。",
    "我今天很高兴，因为天气很好。",
    "Привет, как дела? Всё хорошо, спасибо.",
    "La pizza margherita è nata a Napoli.",
    # --- places, people, history ---
    "Paris is the capital of France, and Berlin is the capital of Germany.",
    "The Great Wall of China stretches for thousands of kilometres.",
    "Albert Einstein published the theory of general relativity in 1915.",
    "The Roman Empire fell in the West in 476 AD.",
    "Mount Everest, on the border of Nepal and China, is the tallest mountain on Earth.",
    "Shakespeare wrote Hamlet, Macbeth, and Romeo and Juliet.",
    "The Amazon rainforest spans nine countries in South America.",
    "Neil Armstrong was the first person to walk on the Moon in 1969.",
    "Tokyo, New York, London and Sydney are major global cities.",
    "Marie Curie won Nobel Prizes in both physics and chemistry.",
    # --- food, sports, music ---
    "Add two cups of flour, one teaspoon of salt, and a pinch of sugar.",
    "The striker scored in the 89th minute to win the match 2-1.",
    "She plays the violin in the city orchestra.",
    "Basketball, soccer, tennis and baseball are popular sports.",
    "Sushi, tacos, curry and pasta are my favourite foods.",
    "The guitarist tuned his strings before the concert began.",
    # --- legal / business / formal ---
    "The parties hereby agree that this contract shall be governed by the laws of Delaware.",
    "Please find attached the quarterly report for your review.",
    "Our mission is to empower every person and organization to achieve more.",
    "The defendant pleaded not guilty to all charges.",
    "Dear Sir or Madam, I am writing to apply for the position of software engineer.",
    # --- questions / dialogue / instructions ---
    "What is the capital of Australia? The capital of Australia is Canberra.",
    "Can you help me fix my bike? Sure, what seems to be the problem?",
    "How do I reset my password? Click 'Forgot password' on the login page.",
    "Q: Why is the sky blue? A: Because of Rayleigh scattering of sunlight.",
    "First, preheat the oven. Second, mix the ingredients. Finally, bake for 30 minutes.",
    "Please don't touch that! It's extremely hot.",
    # --- negation, logic, comparison ---
    "It is not true that all birds can fly; penguins cannot.",
    "If it rains, then the ground gets wet. The ground is not wet, so it did not rain.",
    "An elephant is much bigger than a mouse, but a mouse is faster than a snail.",
    "Neither the manager nor the employees knew about the change.",
    # --- repetition / patterns / lists ---
    "apple, banana, cherry, apple, banana, cherry, apple, banana, cherry",
    "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.",
    "January, February, March, April, May, June, July, August.",
    "A B C D E F G H I J K L M N O P",
    "red, orange, yellow, green, blue, indigo, violet",
    # --- web / internet / misc formatting ---
    "Visit https://www.example.com/docs for more information.",
    "Contact us at support@example.org or call (555) 123-4567.",
    "#MondayMotivation Keep pushing, you're almost there! 💪",
    "LOL that's so funny 😂😂 I can't stop laughing",
    "## Installation\n\n1. Clone the repo\n2. Run `npm install`\n3. Start the server",
    "WARNING: Do not operate heavy machinery after taking this medication.",
    # --- health, animals, nature ---
    "Regular exercise and a balanced diet reduce the risk of heart disease.",
    "Wolves live in packs and communicate by howling.",
    "The oak tree lost its leaves in autumn and stood bare through the winter.",
    "Dolphins are highly intelligent marine mammals.",
    "The patient reported a headache, fever, and a sore throat.",
    # --- abstract / philosophy / religion ---
    "I think, therefore I am.",
    "Justice delayed is justice denied.",
    "Love is patient, love is kind.",
    "Freedom of speech is a fundamental human right.",
    "Time is an illusion, and lunchtime doubly so.",
    # --- technology / AI ---
    "Large language models predict the next token based on the previous tokens.",
    "The neural network was trained with gradient descent on millions of images.",
    "My phone battery died, so I couldn't call you back.",
    "The server returned a 404 error because the page was not found.",
    "Encryption keeps your messages private from eavesdroppers.",
    # --- pronouns, gendered / plural / tense variety ---
    "They were going to the store, but then they changed their minds.",
    "He will have finished the project by next Friday.",
    "We had already eaten when the guests arrived.",
    "The children's toys were scattered all over the floor.",
    "She sells seashells by the seashore.",
]

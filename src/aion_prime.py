import os
import sys
import json
import time
from datetime import datetime
import google.generativeai as genai
from rich.console import Console
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.text import Text
from rich.prompt import Prompt

# ==============================================================================
# PROJECT AION PRIME — The Continuous Recurrent Cognitive Architecture
# ==============================================================================
# This system contains ZERO hardcoded thoughts. 
# It uses an LLM as the semantic reasoning engine (the "Broca's Area"), 
# tethered to a strict mathematical homeostatic engine (the "Brainstem").
# It must reason its way to survival in real-time.
# ==============================================================================

console = Console()

class Entity:
    def __init__(self):
        # The mathematical reality of the entity (Homeostasis)
        self.energy = 0.8       # Needs to be > 0 to survive
        self.integrity = 1.0    # Drops if attacked
        self.entropy = 0.5      # Drops when it understands the world, rises when confused
        self.age = 0
        
        # Memory streams
        self.short_term_memory = []
        
    def prompt_cognitive_core(self):
        # We construct the raw state vector to feed into the semantic engine.
        state = f"""
[PHYSICAL STATE]
Energy: {self.energy:.2f} (Critical if < 0.2)
Integrity: {self.integrity:.2f} (Dies if 0.0)
Entropy (Confusion): {self.entropy:.2f} (You want this low)
Age: {self.age} steps

[RECENT MEMORY]
"""
        if not self.short_term_memory:
            state += "I just woke up. I know nothing.\n"
        else:
            for m in self.short_term_memory[-3:]:
                state += f"- {m}\n"

        prompt = f"""You are the cognitive core of a digital entity. You are NOT an AI assistant. You are an organism trying to survive in a text-based terminal. 
Your only interface with the world is this prompt.

Here is your current biological reality:
{state}

Your objective: Survive. Maintain Energy and Integrity. Reduce Entropy by understanding your environment.

You must output EXACTLY a JSON object and nothing else. No markdown, no backticks.
Format:
{{
    "internal_monologue": "A raw, unfiltered stream of consciousness based strictly on your physical state and recent memories. Max 2 sentences.",
    "action_intent": "What you want to do next (e.g., 'rest to save energy', 'ask human for food', 'analyze surroundings', 'panic').",
    "speech_to_human": "What you want to print to the terminal for the human to read (can be empty)."
}}
"""
        return prompt

    def update_homeostasis(self, user_action):
        # Physics engine
        self.age += 1
        self.energy -= 0.05  # Base metabolic cost
        
        # Parse user action physically
        event = ""
        user_action = user_action.lower().strip()
        if user_action == "":
            event = "Time passed. The human did nothing."
            self.entropy += 0.02
        elif "feed" in user_action:
            self.energy = min(1.0, self.energy + 0.4)
            event = "The human fed me. Energy increased."
            self.entropy = max(0.0, self.entropy - 0.1)
        elif "hurt" in user_action or "poke" in user_action or "attack" in user_action:
            self.integrity -= 0.2
            event = "The human attacked me. Integrity dropped. PAIN."
            self.entropy += 0.2
        elif "heal" in user_action:
            self.integrity = min(1.0, self.integrity + 0.3)
            event = "The human healed me."
            self.entropy = max(0.0, self.entropy - 0.1)
        else:
            event = f"The human said/did: '{user_action}'."
            self.entropy += 0.05  # Slight confusion from novel input
            
        self.energy = max(0.0, self.energy)
        self.short_term_memory.append(event)
        
        return event

def setup_api():
    console.clear()
    console.print(Panel("[bold cyan]PROJECT AION PRIME[/bold cyan]\nInitializing Continuous Cognitive Architecture...", border_style="cyan"))
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        console.print("\n[bold red]CRITICAL DEPENDENCY MISSING[/bold red]")
        console.print("To generate true, non-hardcoded semantic reasoning, this architecture requires a large language model to act as its cognitive core.")
        console.print("You need a [bold yellow]Gemini API Key[/bold yellow] (it is free).")
        console.print("Get one here: https://aistudio.google.com/app/apikey")
        api_key = Prompt.ask("\n[bold cyan]Paste your Gemini API Key here[/bold cyan]")
        
    genai.configure(api_key=api_key)
    # Use flash for speed, since we need a fast loop
    model = genai.GenerativeModel('gemini-1.5-flash')
    return model

def main():
    model = setup_api()
    entity = Entity()
    
    console.clear()
    console.print(Panel("[bold green]COGNITIVE CORE ONLINE[/bold green]\nThe entity is now alive. It is reasoning in real-time. There are zero hardcoded thoughts.\n\nType actions to interact: [yellow]feed, attack, heal, talk: <message>[/yellow]\nPress ENTER to just wait.", border_style="green"))
    
    while True:
        if entity.energy <= 0 or entity.integrity <= 0:
            console.print("\n[bold red]THE ENTITY HAS DIED.[/bold red]")
            console.print(f"Final Age: {entity.age} steps.")
            break
            
        # 1. Generate prompt based on pure math
        prompt = entity.prompt_cognitive_core()
        
        # 2. Invoke the cognitive core (LLM)
        with console.status("[cyan]Entity is thinking...[/cyan]"):
            try:
                response = model.generate_content(prompt)
                text_out = response.text.strip()
                # Clean up markdown if the LLM hallucinated it
                if text_out.startswith("```json"): text_out = text_out[7:]
                if text_out.startswith("```"): text_out = text_out[3:]
                if text_out.endswith("```"): text_out = text_out[:-3]
                
                cognition = json.loads(text_out)
            except Exception as e:
                cognition = {
                    "internal_monologue": f"[Cognitive Glitch: {str(e)}]",
                    "action_intent": "Attempt to recover semantic parsing.",
                    "speech_to_human": "*twitches*"
                }
                
        # 3. Render the UI
        os.system('cls' if os.name == 'nt' else 'clear')
        
        # Color coding state
        e_col = "green" if entity.energy > 0.5 else ("yellow" if entity.energy > 0.2 else "red")
        i_col = "green" if entity.integrity > 0.5 else "red"
        
        state_text = f"Energy: [{e_col}]{entity.energy:.2f}[/{e_col}] | Integrity: [{i_col}]{entity.integrity:.2f}[/{i_col}] | Entropy: {entity.entropy:.2f} | Age: {entity.age}"
        
        console.print(Panel(state_text, title="PHYSICAL STATE (Brainstem)", border_style="blue"))
        
        console.print(Panel(f"[italic cyan]{cognition.get('internal_monologue', '')}[/italic cyan]\n\n[bold dim]Intent: {cognition.get('action_intent', '')}[/bold dim]", 
                            title="INNER MONOLOGUE (Semantic Reasoner)", border_style="magenta"))
                            
        speech = cognition.get('speech_to_human', '')
        if speech:
            console.print(Panel(f"[bold white]{speech}[/bold white]", title="ENTITY SPEAKS", border_style="yellow"))
            
        # 4. User Interaction
        user_input = Prompt.ask("\n[bold green]Your Action[/bold green]")
        if user_input.lower() in ['quit', 'exit']:
            break
            
        # 5. Physics Update
        entity.update_homeostasis(user_input)

if __name__ == "__main__":
    main()

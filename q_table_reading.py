import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



def print_q_table(q_table_path='trained_q_table.npy'):
    q_table = np.load(q_table_path)
    
    # Create a readable format
    states = list(range(q_table.shape[0]))
    actions = list(range(q_table.shape[1]))
    
    # Convert to DataFrame for formatting
    df = pd.DataFrame(q_table, 
                     index=[f'State {i}' for i in states],
                     columns=[f'Action {i}' for i in actions])
    
    print("Q-Table:")
    print(df.round(3)) 
    
    #best action for each state
    print("\nBest Actions per State:")
    for state in states:
        best_action = np.argmax(q_table[state])
        best_value = q_table[state, best_action]
        print(f"State {state:2d}: Best action = {best_action} (Q-value = {best_value:.3f})")

if __name__ == "__main__":
    print_q_table()
import heapq
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class Node:
    def __init__(self, key, val):
        self.key = key
        self.val = val
        self.left = None
        self.right = None
        self.height = 1

class AVLTree:
    def insert(self, root, key, val):
        if not root:
            return Node(key, val)
        elif key < root.key:
            root.left = self.insert(root.left, key, val)
        else:
            root.right = self.insert(root.right, key, val)
        root.height = 1 + max(self.get_h(root.left), self.get_h(root.right))
        b = self.get_b(root)
        if b > 1 and key < root.left.key:
            return self.r_rotate(root)
        if b < -1 and key > root.right.key:
            return self.l_rotate(root)
        if b > 1 and key > root.left.key:
            root.left = self.l_rotate(root.left)
            return self.r_rotate(root)
        if b < -1 and key < root.right.key:
            root.right = self.r_rotate(root.right)
            return self.l_rotate(root)
        return root
    def l_rotate(self, z):
        y = z.right
        T2 = y.left
        y.left = z
        z.right = T2
        z.height = 1 + max(self.get_h(z.left), self.get_h(z.right))
        y.height = 1 + max(self.get_h(y.left), self.get_h(y.right))
        return y
    def r_rotate(self, z):
        y = z.left
        T3 = y.right
        y.right = z
        z.left = T3
        z.height = 1 + max(self.get_h(z.left), self.get_h(z.right))
        y.height = 1 + max(self.get_h(y.left), self.get_h(y.right))
        return y
    def get_h(self, root):
        if not root: return 0
        return root.height
    def get_b(self, root):
        if not root: return 0
        return self.get_h(root.left) - self.get_h(root.right)

class PriorityQueue:
    def __init__(self):
        self.q = []
    def push(self, item, priority):
        heapq.heappush(self.q, (priority, item))
    def pop(self):
        return heapq.heappop(self.q)[1]
    def is_empty(self):
        return len(self.q) == 0

categories = ['Burger', 'Beverage', 'Sides', 'Dessert']
menu = {
    'Cheeseburger': {'price': 5.99, 'category': 'Burger'},
    'Double Burger': {'price': 7.99, 'category': 'Burger'},
    'Vegan Burger': {'price': 8.99, 'category': 'Burger'},
    'Coke': {'price': 1.99, 'category': 'Beverage'},
    'Sprite': {'price': 1.99, 'category': 'Beverage'},
    'Fries': {'price': 2.99, 'category': 'Sides'},
    'Onion Rings': {'price': 3.49, 'category': 'Sides'},
    'Ice Cream': {'price': 2.49, 'category': 'Dessert'},
    'Milkshake': {'price': 4.99, 'category': 'Dessert'}
}
staff = ['Alice', 'Bob', 'Charlie', 'Dave']

np.random.seed(101)
num_orders = 50000

start_date = datetime(2026, 6, 25, 8, 0, 0)
orders = []
pq = PriorityQueue()
tree = AVLTree()
root = None

current_time = start_date
menu_keys = list(menu.keys())

base_prep = {'Beverage': 1.5, 'Dessert': 2.5, 'Sides': 3.5, 'Burger': 5.0}
staff_speed = {'Alice': 0.9, 'Bob': 1.0, 'Charlie': 1.05, 'Dave': 1.15}

for i in range(num_orders):
    item_name = np.random.choice(menu_keys, p=[0.2, 0.1, 0.1, 0.15, 0.1, 0.15, 0.05, 0.05, 0.1])
    qty = np.random.randint(1, 4)
    staff_name = np.random.choice(staff)
    
    current_time += timedelta(minutes=np.random.randint(1, 5))
    root = tree.insert(root, i, menu[item_name]['price'])

    cat = menu[item_name]['category']
    peak_boost = 3.5 if current_time.hour in (12, 13, 19, 20, 21) else 0.0
    load_mean = base_prep[cat] + 0.85 * qty + peak_boost
    wait_val = max(1, int(round(load_mean * staff_speed[staff_name] + np.random.gamma(shape=2.0, scale=1.2))))
    pq.push(i, wait_val)
    
    orders.append({
        'order_id': i,
        'timestamp': current_time,
        'item': item_name,
        'category': cat,
        'price': menu[item_name]['price'],
        'quantity': qty,
        'total_amt': menu[item_name]['price'] * qty,
        'staff': staff_name,
        'wait_time': wait_val,
        'rating': np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.05, 0.1, 0.3, 0.5])
    })

df = pd.DataFrame(orders)

conn = sqlite3.connect('fastfood_advanced.db')
df.to_sql('orders_data', conn, if_exists='replace', index=False)

query = """
SELECT 
    item, 
    SUM(total_amt) as revenue, 
    AVG(wait_time) as avg_wait, 
    AVG(rating) as avg_rating,
    COUNT(*) as sales_count
FROM orders_data 
GROUP BY item
ORDER BY revenue DESC
"""
df_analysis = pd.read_sql(query, conn)
conn.close()

plt.figure(figsize=(10,6))
plt.bar(df_analysis['item'], df_analysis['revenue'], color='skyblue')
plt.xlabel('Item')
plt.ylabel('Total Revenue ($)')
plt.title('Revenue by Item')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('revenue_plot.png')
plt.close()

plt.figure(figsize=(10,6))
plt.scatter(df_analysis['avg_wait'], df_analysis['avg_rating'], color='red')
plt.xlabel('Average Wait Time (mins)')
plt.ylabel('Average Rating')
plt.title('Wait Time vs Rating')
plt.tight_layout()
plt.savefig('wait_vs_rating.png')
plt.close()

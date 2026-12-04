import random
import time

from locust import FastHttpUser, constant, task

CATEGORIES = [
    "grocery_pos", "shopping_net", "gas_transport", "misc_net",
    "entertainment", "food_dining", "health_fitness", "travel",
]
CARD_POOL = [4000000000000000 + i for i in range(500)]


class FraudScorerUser(FastHttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.ts = int(time.time())

    @task
    def score_transaction(self):
        self.ts += random.randint(1, 30)
        lat = 33.96 + random.uniform(-0.5, 0.5)
        lon = -80.93 + random.uniform(-0.5, 0.5)

        payload = {
            "unix_time": self.ts,
            "cc_num": random.choice(CARD_POOL),
            "category": random.choice(CATEGORIES),
            "amt": round(random.uniform(5.0, 1200.0), 2),
            "lat": lat,
            "long": lon,
            "city_pop": 333497,
            "dob": "1985-06-15",
            "merch_lat": lat + random.uniform(-0.2, 0.2),
            "merch_long": lon + random.uniform(-0.2, 0.2),
        }
        self.client.post("/score", json=payload)

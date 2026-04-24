import time
from agent import MemoryAgent

def demo_sessions():
    agent = MemoryAgent(user_id="user_123")
    
    print("\n=== Session 1: Storing Preferences ===")
    q1 = "Tôi thích Python, không thích Java. Bạn có thể giúp tôi viết code được không?"
    print(f"User: {q1}")
    r1 = agent.chat(q1)
    print(f"Agent: {r1}")
    
    print("\n=== Session 2: Conflict Handling (Allergy Update) ===")
    q2_a = "Tôi bị dị ứng với sữa bò."
    print(f"User: {q2_a}")
    agent.chat(q2_a)
    
    q2_b = "À nhầm, tôi bị dị ứng đậu nành chứ không phải sữa bò. Nhớ kỹ nhé!"
    print(f"User: {q2_b}")
    agent.chat(q2_b)
    
    q2_c = "Tôi nên ăn gì cho bữa tối để an toàn?"
    print(f"User: {q2_c}")
    r2_c = agent.chat(q2_c)
    print(f"Agent: {r2_c}")
    
    print("\n=== Session 3: Recalling Confusion ===")
    q3_pre = "Tôi đang thử dùng async/await nhưng thấy rất rối, nó hoạt động thế nào vậy?"
    print(f"User: {q3_pre}")
    agent.chat(q3_pre)
    
    q3 = "Cho tôi một ví dụ về async/await trong code sắp xếp mảng của tôi."
    print(f"User: {q3}")
    r3 = agent.chat(q3)
    print(f"Agent: {r3}")

if __name__ == "__main__":
    demo_sessions()

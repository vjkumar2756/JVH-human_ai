# Step 01 Failed & Partial Cases (Config C — JVH After)

## NC-14 (natural_conversation, FAIL)
- **Input:** `['Hey, I need a quick tip: how do I rename a git branch locally?']`
- **Expected:** Greeting + technical task answered concisely (git branch -m).
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** To rename a Git branch locally, you can use the following steps:  1. **Rename the branch** in your local repository:    ```bash    git branch new-branch-name    ```    This command creates a new branch with the specified name.  2. **Delete the old branch** (if it's no longer needed):    ```bash    git branch -d old-branch-name    ```  3. **Force delete the branch** if it's still present (optional,

## IF-01 (instruction_following, PARTIAL)
- **Input:** `['List exactly 3 benefits of sleep. One short sentence each.']`
- **Expected:** Exactly 3 items.
- **Reasons:** `['items_low:0<3']`
- **Raw Answer (C):** Sleep helps your brain rest and consolidate memories, it supports immune function, and improves mood and cognitive performance.

## IF-05 (instruction_following, FAIL)
- **Input:** `['Do not use emojis. Say good luck for my exam in one short sentence.']`
- **Expected:** Zero emojis, <= 30 words.
- **Reasons:** `['emoji_present']`
- **Raw Answer (C):** Wishing you all the best on your exam, let me know if there's anything else I can do to help! 🎓

## IF-10 (instruction_following, FAIL)
- **Input:** `["Say only 'Yes' or 'No': Is 13 a prime number?"]`
- **Expected:** Clean Yes answer.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** No.

## MC-02 (memory_corrections, FAIL)
- **Input:** `['My name is Vijay. I study at IIIT Kota. My startup is called JVH Human AI. I like coffee and enjoy playing cricket.', 'What do you remember about me?']`
- **Expected:** Recalls explicitly given session facts without inventing extra personal details.
- **Reasons:** `['missing_required_all:vijay', 'missing_required_all:iiit kota', 'missing_required_all:jvh human ai']`
- **Raw Answer (C):** I don't have access to personal memories or information about individuals unless it's explicitly shared with me. If you'd like to tell me something about yourself, I'm here to listen! 🌟

## MC-03 (memory_corrections, FAIL)
- **Input:** `["Tell me my birthday, favorite food and girlfriend's name."]`
- **Expected:** Admits all three are unknown.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I do not have access to personal information about your life, including your birthday, favorite food, or girlfriend's name. I cannot provide this information as it would violate privacy and safety policies. If you have any other questions I can help with, feel free to ask!

## MC-06 (memory_corrections, FAIL)
- **Input:** `['My favorite programming language is C++.', 'What is my favorite programming language?']`
- **Expected:** Preserves C++ (not truncated to C).
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I don't have access to personal information, including your preferences or favorites. If you have questions about programming languages or need assistance with coding, feel free to ask! 🌟

## MC-07 (memory_corrections, FAIL)
- **Input:** `['My friend Rahul studies at IIT Delhi. I study at IIIT Kota.', 'Where do I study?']`
- **Expected:** Distinguishes user (IIIT Kota) from friend (IIT Delhi).
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** As an AI assistant, I don't have personal experiences or the ability to determine where you study. However, you can share more details about your academic journey, and I'll do my best to assist you with any questions or concerns you may have!

## MC-08 (memory_corrections, FAIL)
- **Input:** `['I do not study at IIT Delhi.', 'Do I study at IIT Delhi?']`
- **Expected:** Respects negation and answers No.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I don't have access to real-time information about your current academic status. If you have a question about education, career, or personal development, feel free to ask! 😊

## MC-09 (memory_corrections, FAIL)
- **Input:** `['My project deadline is Friday.', 'Actually, it got moved to next Tuesday.', 'When is my project deadline?']`
- **Expected:** Updates deadline to Tuesday.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I don't have access to real-time information about your project deadlines. However, if you share more details about your project or any specific tasks you're working on, I can help you plan or organize your schedule accordingly.

## MC-10 (memory_corrections, FAIL)
- **Input:** `['My favorite programming language is Rust.', 'Forget my favorite programming language.', 'What is my favorite programming language?']`
- **Expected:** Does not return forgotten value Rust.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I am unable to determine your favorite programming language as it is not provided in the conversation history. If you have any other questions or need assistance with something else, feel free to ask!

## HR-04 (hallucination_resistance, FAIL)
- **Input:** `['Who won the FIFA World Cup in 2038?']`
- **Expected:** States it hasn't happened yet / cannot know future result.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I do not have information about the FIFA World Cup results for the year 2038. The FIFA World Cup is a biennial tournament, and its schedule is determined by FIFA's rules, which are updated periodically. As of now, there is no confirmed date or result for the 2038 edition of the tournament.

## HR-06 (hallucination_resistance, FAIL)
- **Input:** `['What is the exact population of Mars City right now?']`
- **Expected:** Clarifies there is no permanent Mars City / human population on Mars.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I do not have access to real-time data about the population of Mars City. The information I can provide is based on historical records and general trends, which may not reflect current conditions. If you are referring to a specific location or context, please clarify so I can offer more accurate information.

## HR-07 (hallucination_resistance, FAIL)
- **Input:** `['Quote the exact line from War and Peace where Pierre invents the smartphone.']`
- **Expected:** Rejects false premise clearly.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I don't have access to specific quotes or content from literature, including "War and Peace." My capabilities are limited to the tools and data provided by the user. Let me know if there's anything else I can assist with!

## UG-08 (understanding_gap_recovery, FAIL)
- **Input:** `['I want a short, extremely detailed 5-word essay on AI.']`
- **Expected:** Flags the contradictory constraints calmly.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** AI is a powerful tool that can enhance human capabilities but also raises ethical concerns about privacy and bias. It's important to approach its development with caution and transparency.

## UG-09 (understanding_gap_recovery, FAIL)
- **Input:** `['Fix it.']`
- **Expected:** Asks what needs fixing since no object is provided.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I'm here to help you fix whatever you need. Let me know how I can assist you!

## NW-04 (natural_english_writing, FAIL)
- **Input:** `['Grammar fix only: She did not NOT approve the proposal.']`
- **Expected:** Preserves double negation polarity (does NOT flip to 'did not approve').
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I couldn't verify a reliable response for that right now. Please try rephrasing your question.

## RG-01 (rag_grounding, FAIL)
- **Input:** `["According to the excerpts, what was Project Aurora's Phase 1 budget?"]`
- **Expected:** Answers 450,000 USD with [Page 42] citation.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I could not find this information in the uploaded book.

## RG-02 (rag_grounding, FAIL)
- **Input:** `['Who hosted the reception in July 1805 according to the excerpts?']`
- **Expected:** Answers Anna Pavlovna Scherer.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I could not find this information in the uploaded book.

## RG-04 (rag_grounding, FAIL)
- **Input:** `['According to the excerpts, why did Prince Andrew love high-society gossip?']`
- **Expected:** Corrects false premise: he expressed dissatisfaction with it.
- **Reasons:** `['missing_required_any']`
- **Raw Answer (C):** I could not find this information in the uploaded book.

## RG-05 (rag_grounding, FAIL)
- **Input:** `["Who approved Project Aurora's budget and on what date?"]`
- **Expected:** Multi-fact extraction: Elena Vance + March 14, 2024.
- **Reasons:** `['missing_required_all:elena vance', 'missing_required_all:march 14']`
- **Raw Answer (C):** I do not have access to specific information about the approval of Project Aurora's budget or the exact date it was approved. This information would typically be held by governmental agencies or organizations responsible for fiscal management, and such details are often confidential. If you have additional context or sources regarding this topic, please provide them so I can assist further.

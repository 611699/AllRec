"""Official LC-Rec instruction families plus DeepSeek augmentation prompts."""


SFT_TEMPLATE = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n### Instruction:\n{instruction}"
    "\n\n### Response:{response}"
)


def _same_response(instructions: list[str], response: str) -> list[dict[str, str]]:
    return [{"instruction": instruction, "response": response} for instruction in instructions]


TASK_PROMPTS: dict[str, list[dict[str, str]]] = {}

TASK_PROMPTS["seqrec"] = _same_response(
    [
        "The user has interacted with items {inters} in chronological order. Can you predict the next possible item that the user may expect?",
        "I find the user's historical interactive items: {inters}, and I want to know what next item the user needs. Can you help me decide?",
        "Here are the user's historical interactions: {inters}, try to recommend another item to the user. Note that the historical interactions are arranged in chronological order.",
        "Based on the items that the user has interacted with: {inters}, can you determine what item would be recommended to him next?",
        "The user has interacted with the following items in order: {inters}. What else do you think the user need?",
        "Here is the item interaction history of the user: {inters}, what to recommend to the user next?",
        "Which item would the user be likely to interact with next after interacting with items {inters}?",
        "By analyzing the user's historical interactions with items {inters}, what is the next expected interaction item?",
        "After interacting with items {inters}, what is the next item that could be recommended for the user?",
        "Given the user's historical interactive items arranged in chronological order: {inters}, can you recommend a suitable item for the user?",
        "Considering the user has interacted with items {inters}. What is the next recommendation for the user?",
        "What is the top recommended item for the user who has previously interacted with items {inters} in order?",
        "The user has interacted with the following items in the past in order: {inters}. Please predict the next item that the user most desires based on the given interaction records.",
        "Using the user's historical interactions as input data, suggest the next item that the user is highly likely to enjoy. The historical interactions are provided as follows: {inters}.",
        "You can access the user's historical item interaction records: {inters}. Now your task is to recommend the next potential item to him, considering his past interactions.",
        "You have observed that the user has interacted with the following items: {inters}, please recommend a next item that you think would be suitable for the user.",
        "You have obtained the ordered list of user historical interaction items, which is as follows: {inters}. Using this history as a reference, please select the next item to recommend to the user.",
    ],
    "{item}",
)

TASK_PROMPTS["item2index"] = (
    _same_response(
        [
            'Which item has the title: "{title}"?',
            'Which item is assigned the title: "{title}"?',
            'An item is called "{title}", could you please let me know which item it is?',
            'Which item is called "{title}"?',
            'One of the items is named "{title}", can you tell me which item this is?',
            'What is the item that goes by the title "{title}"?',
        ],
        "{item}",
    )
    + _same_response(
        [
            'An item can be described as follows: "{description}". Which item is it describing?',
            'Can you tell me what item is described as "{description}"?',
            'Can you provide the item that corresponds to the following description: "{description}"?',
            'Which item has the following characteristics: "{description}"?',
            'Which item is characterized by the following description: "{description}"?',
            'I am curious to know which item can be described as follows: "{description}". Can you tell me?',
        ],
        "{item}",
    )
    + _same_response(
        [
            'An item is called "{title}" and described as "{description}", can you tell me which item it is?',
            'Could you please identify what item is called "{title}" and described as "{description}"?',
            'Which item is called "{title}" and has the characteristics described below: "{description}"?',
            'Please show me which item is named "{title}" and its corresponding description is: "{description}".',
            'Determine which item this is by its title and description. The title is: "{title}", and the description is: "{description}".',
            'Based on the title: "{title}", and the description: "{description}", answer which item is this?',
            'Can you identify the item from the provided title: "{title}", and description: "{description}"?',
        ],
        "{item}",
    )
)

TASK_PROMPTS["index2item"] = (
    _same_response(
        [
            "What is the title of item {item}?",
            "What title is assigned to item {item}?",
            "Could you please tell me what item {item} is called?",
            "Can you provide the title of item {item}?",
            "What item {item} is referred to as?",
            "Would you mind informing me about the title of item {item}?",
        ],
        "{title}",
    )
    + _same_response(
        [
            "Please provide a description of item {item}.",
            "Briefly describe item {item}.",
            "Can you share with me the description corresponding to item {item}?",
            "What is the description of item {item}?",
            "How to describe the characteristics of item {item}?",
            "Could you please tell me what item {item} looks like?",
        ],
        "{description}",
    )
    + _same_response(
        [
            "What is the title and description of item {item}?",
            "Can you provide the corresponding title and description for item {item}?",
            "Please tell me what item {item} is called, along with a brief description of it.",
            "Would you mind informing me about the title of the item {item} and how to describe its characteristics?",
            "I need to know the title and description of item {item}. Could you help me with that?",
        ],
        "{title}\n\n{description}",
    )
)

TASK_PROMPTS["fusionseqrec"] = (
    _same_response(
        [
            "The user has sequentially interacted with items {inters}. Can you recommend the next item for him? Tell me the title of the item？",
            "Based on the user's historical interactions: {inters}, try to predict the title of the item that the user may need next.",
            "Utilizing the user's past ordered interactions, which include items {inters}, please recommend the next item you think is suitable for the user and provide its title.",
            "After interacting with items {inters}, what is the most probable item for the user to interact with next? Kindly provide the item's title.",
        ],
        "{title}",
    )
    + _same_response(
        [
            "Please review the user's historical interactions: {inters}, and describe what kind of item he still needs.",
            "Here is the item interaction history of the user: {inters}, please tell me what features he expects from his next item.",
            "By analyzing the user's historical interactions with items {inters}, can you infer what the user's next interactive item will look like?",
            "Access the user's historical item interaction records: {inters}. Your objective is to describe the next potential item for him, taking into account his past interactions.",
        ],
        "{description}",
    )
    + _same_response(
        [
            "Given the title sequence of user historical interactive items: {inter_titles}, can you recommend a suitable next item for the user?",
            "I possess a user's past interaction history, denoted by the title sequence of interactive items: {inter_titles}, and I am interested in knowing the user's next most desired item. Can you help me?",
            "Considering the title sequence of user history interaction items: {inter_titles}. What is the next recommendation for the user?",
            "You have obtained the ordered title list of user historical interaction items, as follows: {inter_titles}. Based on this historical context, kindly choose the subsequent item for user recommendation.",
        ],
        "{item}",
    )
)

TASK_PROMPTS["itemsearch"] = _same_response(
    [
        'Here is the historical interactions of a user: {inters}. And his personalized preferences are as follows: "{explicit_preference}". Your task is to recommend an item that is consistent with the user\'s preference.',
        'The user has interacted with a list of items, which are as follows: {inters}. Based on these interacted items, the user current intent is as follows "{user_related_intention}", and your task is to generate an item that matches the user\'s current intent.',
        'As a recommender system, you are assisting a user who has recently interacted with the following items: {inters}. The user expresses a desire to obtain another item with the following characteristics: "{item_related_intention}". Please recommend an item that meets these criteria.',
        'Using the user\'s current query: "{query}" and his historical interactions: {inters}, you can estimate the user\'s preferences "{explicit_preference}". Please respond to the user\'s query by selecting an item that best matches his preference and query.',
        'The user needs a new item and searches for: "{query}". In addition, he has previously interacted with: {inters}. You can obtain his preference by analyzing his historical interactions: "{explicit_preference}". Can you recommend an item that best matches the search query and preferences?',
        'Based on the user\'s historical interactions with the following items: {inters}. You can infer his preference by observing the historical interactions: "{explicit_preference}". Now the user wants a new item and searches for: "{query}". Please select a suitable item that matches his preference and search intent.',
        'Suppose you are a search engine, now a user searches that: "{query}", can you select an item to respond to the user\'s query?',
        'As a search engine, your task is to answer the user\'s query by generating a related item. The user\'s query is provided as "{query}". Please provide your generated item as your answer.',
        'As a recommender system, your task is to recommend an item that is related to the user\'s request, which is specified as follows: "{query}". Please provide your recommendation.',
        'You meet a user\'s query: "{query}". Please respond to this user by selecting an appropriate item.',
        'Your task is to recommend the best item that matches the user\'s query. Here is the search query of the user: "{query}", tell me the item you recommend.',
    ],
    "{item}",
)

TASK_PROMPTS["preferenceobtain"] = _same_response(
    [
        "The user has interacted with items {inters} in chronological order. Please estimate his preferences.",
        "Based on the items that the user has interacted with: {inters}, can you infer what preferences he has?",
        "Can you provide a summary of the user's preferences based on his historical interactions: {inters}?",
        "After interacting with items {inters} in order, what preferences do you think the user has?",
        "Here is the item interaction history of the user: {inters}, could you please infer the user's preferences.",
        "Based on the user's historical interaction records: {inters}, what are your speculations about his preferences?",
        "Given the user's historical interactive items arranged in chronological order: {inters}, what can be inferred about the preferences of the user?",
        "Can you speculate on the user's preferences based on his historical item interaction records: {inters}?",
        "What is the preferences of a user who has previously interacted with items {inters} sequentially?",
        "Using the user's historical interactions as input data, summarize the user's preferences. The historical interactions are provided as follows: {inters}.",
        "Utilizing the ordered list of the user's historical interaction items as a reference, please make an informed estimation of the user's preferences. The historical interactions are as follows: {inters}.",
    ],
    "{explicit_preference}",
)


DEEPSEEK_INTENTION_PROMPT = """After purchasing a {category} item named {title}, a user wrote this review:
{review}

Infer (1) the user's current preference and (2) characteristics of the desired item.
Return only a JSON object with string fields user_related_intention and item_related_intention.
Summarize concisely and directly. Each field must contain at most 100 English words.
Do not add explanations, lists, or extra fields. Do not include the item title in
user_related_intention."""


DEEPSEEK_PREFERENCE_PROMPT = """A user purchased the following {category} items in chronological order:
{titles}

Infer three concise preference summaries. Return only a JSON object with string fields
overall_preference, long_term_preference, and short_term_preference. Summarize concisely
and directly. Each field must contain at most 100 English words. Do not add explanations,
lists, extra fields, or item titles."""

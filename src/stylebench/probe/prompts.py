"""Matched 10-topic prompt bank aligned 1-to-1 with data/public/human_public_domain.jsonl."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptSpec:
    """One controlled essay prompt paired with a human_public_domain.jsonl topic."""

    id: str
    topic: str
    instruct_prompt: str
    base_prefix: str


BENCHMARK_PROMPTS: tuple[PromptSpec, ...] = (
    PromptSpec(
        id="p01_storytelling",
        topic="storytelling_and_humor",
        instruct_prompt=(
            "Write a 220-word personal essay on what separates a genuinely funny story "
            "from a forgettable joke, focusing on pacing and delivery."
        ),
        base_prefix=(
            "Essay: On Storytelling and Humor\n\n"
            "Most people think a funny story succeeds because of its punchline, but "
        ),
    ),
    PromptSpec(
        id="p02_rest_laziness",
        topic="rest_and_creative_laziness",
        instruct_prompt=(
            "Write a 220-word personal essay defending the quiet pleasure of lying in bed "
            "and doing nothing as a spur to imagination."
        ),
        base_prefix=(
            "Essay: On Lying in Bed\n\n"
            "Lying in bed past the hour when busy people expect you to rise is often "
        ),
    ),
    PromptSpec(
        id="p03_juries_experts",
        topic="laypeople_vs_experts_in_juries",
        instruct_prompt=(
            "Write a 220-word essay explaining why ordinary citizens on a jury can sometimes "
            "judge human affairs more clearly than hardened legal specialists."
        ),
        base_prefix=(
            "Essay: Ordinary Citizens vs. Legal Experts\n\n"
            "When a man spends thirty years inside a courtroom, the danger is not that he "
        ),
    ),
    PromptSpec(
        id="p04_self_reliance",
        topic="individualism_and_independent_thought",
        instruct_prompt=(
            "Write a 220-word essay on why trusting your own independent judgment is harder "
            "and more valuable than repeating popular opinions."
        ),
        base_prefix=(
            "Essay: On Independent Thought\n\n"
            "There comes a moment in every person's education when borrowed opinions stop "
        ),
    ),
    PromptSpec(
        id="p05_compensation",
        topic="cause_and_effect_in_human_affairs",
        instruct_prompt=(
            "Write a 220-word essay on how every shortcut or unfair advantage carries a "
            "hidden cost in human life."
        ),
        base_prefix=(
            "Essay: On Hidden Costs and Consequences\n\n"
            "Every shortcut looks cheap on the afternoon you take it, yet the bill "
        ),
    ),
    PromptSpec(
        id="p06_friendship",
        topic="honesty_and_depth_in_friendship",
        instruct_prompt=(
            "Write a 220-word essay on why real friendship demands blunt honesty rather "
            "than polite flattery."
        ),
        base_prefix=(
            "Essay: On Honest Friendship\n\n"
            "Polite strangers will agree with almost anything you say over coffee, which is "
        ),
    ),
    PromptSpec(
        id="p07_history_experience",
        topic="how_personal_experience_explains_history",
        instruct_prompt=(
            "Write a 220-word essay on how your own everyday experiences help you understand "
            "distant historical events better than memorizing dates."
        ),
        base_prefix=(
            "Essay: Understanding History Through Personal Life\n\n"
            "History looks dead on the page only so long as you treat it as a list of "
        ),
    ),
    PromptSpec(
        id="p08_circles_growth",
        topic="growth_change_and_expanding_perspectives",
        instruct_prompt=(
            "Write a 220-word essay on how outgrowing your old certainties expands your "
            "horizon throughout life."
        ),
        base_prefix=(
            "Essay: On Outgrowing Old Certainties\n\n"
            "Every idea that feels permanent at eighteen looks smaller ten years later, "
        ),
    ),
    PromptSpec(
        id="p09_intellect_ideas",
        topic="how_new_ideas_form_in_the_mind",
        instruct_prompt=(
            "Write a 220-word essay on how genuinely original ideas take shape in the mind "
            "through both active study and quiet reflection."
        ),
        base_prefix=(
            "Essay: How New Ideas Form\n\n"
            "You cannot bully a new idea into appearing on schedule by staring harder at "
        ),
    ),
    PromptSpec(
        id="p10_art_creativity",
        topic="purpose_of_art_and_creativity",
        instruct_prompt=(
            "Write a 220-word essay on what art does for ordinary people that practical "
            "tools and facts alone cannot."
        ),
        base_prefix=(
            "Essay: Why Art Matters\n\n"
            "Practical tools help us survive the day, yet the things people remember for "
        ),
    ),
)

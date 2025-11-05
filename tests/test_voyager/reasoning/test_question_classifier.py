import pytest
from typing import Any, cast
from voyager.reasoning.question_classifier import QuestionClassifier
from voyager.state.enums import QuestionType

class MockLLM:
    """Simulated small reasoning model for fallback tests."""
    def __init__(self, response_content: str):
        self._response = response_content

    def __call__(self, prompt: str):
        class Response:
            content: str
            def __init__(self, content: str = "") -> None:
                self.content = content
        r = Response(self._response)
        return r

    # If QuestionClassifier expects an 'invoke' method, alias __call__ to 'invoke'
    def invoke(self, prompt: str):
        return self.__call__(prompt)
    
@pytest.fixture
def classifier():
    c = QuestionClassifier(enable_llm_fallback=False)
    return c

def test_basic_identification_patterns(classifier):
    assert classifier.classify("What do you see in this picture?")[0] == QuestionType.BASIC_IDENTIFICATION
    assert classifier.classify("What is this?")[0] == QuestionType.BASIC_IDENTIFICATION

def test_object_focused_patterns(classifier):
    assert classifier.classify("Is there a cat?")[0] == QuestionType.OBJECT_FOCUSED
    assert classifier.classify("How many apples are there?")[0] == QuestionType.OBJECT_FOCUSED
    assert classifier.classify("What color is the car?")[0] == QuestionType.OBJECT_FOCUSED


def test_empty_question(classifier):
    qtype, conf = classifier.classify("")
    assert qtype is None
    assert conf == 0.0


def test_fallback_to_llm(monkeypatch):
    clf = QuestionClassifier(enable_llm_fallback=True)
    # use a typing cast to bypass the ChatOpenAI type for the test-only mock
    clf.llm = cast(Any, MockLLM("object_focused"))

    qtype, conf = clf.classify("Tell me something about the photo.")
    assert qtype == QuestionType.OBJECT_FOCUSED
    assert conf == pytest.approx(0.75, rel=1e-2)
    assert conf == pytest.approx(0.75, rel=1e-2)


def test_llm_returns_unexpected(monkeypatch):
    clf = QuestionClassifier(enable_llm_fallback=True)
    clf.llm = cast(Any, MockLLM("completely unrelated response"))
    qtype, conf = clf.classify("Explain this image")
    assert qtype == QuestionType.BASIC_IDENTIFICATION
    assert conf == pytest.approx(0.5, rel=1e-2)



def test_question_classifier_all_patterns(classifier):
    test_groups = {
        QuestionType.FOOD_IDENTIFICATION: [
            "What food is this?",
            "Identify this dish",
            "What kind of food is this?",
         ],
        QuestionType.RECIPE_QUESTION: [
            "How do I make this?",
            "Recipe for this dish",
            "How to cook this?",
            "How long does it take to cook?",
        ],
        QuestionType.INGREDIENT_ANALYSIS: [
            "What ingredients are in this?",
            "What are the ingredients do we need for this?",
            "What is this made from?",
            "Does this contain dairy?",
        ],
        QuestionType.NUTRITION_QUERY: [
            "How many calories?",
            "calories",
            "How many calories do you think this dish has?,"
            "Is this healthy?",
            "What's the protein content?",
            "How many calories do you think this dish has?",
        ],
        QuestionType.CUISINE_CONTEXT: [
            "What country is this from?",
            "What cuisine is this?",
            "Where does this originate?",
            "What is it's origin?",
        ],

    }

    for expected_type, questions in test_groups.items():
        for question in questions:
            result_type, confidence = classifier.classify(question, is_food_image=True)
            assert result_type == expected_type, f"Failed for: {question}"
            assert confidence == 1.0, f"Confidence mismatch for: {question}"

def test_default_food_identification_fallback(classifier):
    """Should default to FOOD_IDENTIFICATION when no specific food pattern matches."""
    test_questions = [
        "Tell me something interesting",     # unrelated
        "What's happening here?",            # general
        "Can you explain this image?",       # generic visual question
        "What is shown here?",               # vague question
        "Do you know this?"                  # non-food question
    ]

    for question in test_questions:
        result_type, confidence = classifier.classify(question, is_food_image=True)
        assert result_type == QuestionType.FOOD_IDENTIFICATION, f"Expected fallback for: {question}"
        assert confidence == 0.8, f"Confidence should be 0.8 for default fallback, got {confidence}"
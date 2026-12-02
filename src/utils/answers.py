"""TutorRL answer matching, shared with the offline Chinese difficulty filter."""

def check_equal(given_answer, real_answer):
    try:
        if str(given_answer).strip().lower() == str(real_answer).strip().lower():
            return True
        return False
        # This below sometimes gives errors.
        # return verify(parse(str(real_answer)), parse(str(given_answer)))
    except Exception as e:
        return False


def extract_answer(solution):
    # Find the last occurrence of '\boxed{'
    last_boxed_start = solution.rfind("\\boxed{")
    if last_boxed_start == -1:
        return None  # No \boxed{} found

    # Start counting braces from the character after '\boxed{'
    start_index = last_boxed_start + len("\\boxed{")
    stack = [1]  # Initial brace count
    end_index = start_index

    # Iterate from start_index to find the matching closing brace
    for i in range(start_index, len(solution)):
        if solution[i] == "{":
            stack.append(1)
        elif solution[i] == "}":
            if stack:
                stack.pop()
                if not stack:
                    end_index = i
                    break

    if stack or end_index <= start_index:
        return None  # No matching closing brace found

    return solution[start_index:end_index]

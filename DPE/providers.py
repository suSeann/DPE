import time

RETRY_ON_CODES   = (429, 500, 502, 503, 504)
RETRY_MAX        = 5
RETRY_BASE_DELAY = 2.0


class GeminiProvider:
    def __init__(self, model_id, api_key, top_p):
        from google import genai
        from google.genai import types
        from google.genai import errors as genai_errors
        self._types = types
        self._errors = genai_errors
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.top_p = top_p

    @staticmethod
    def is_retryable(exc):
        code = getattr(exc, "code", None)
        if code in RETRY_ON_CODES:
            return True
        msg = str(exc).upper()
        return any(s in msg for s in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"))

    def build_config(self, system_prompt, temperature, max_tokens):
        return self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            top_p=self.top_p,
            max_output_tokens=max_tokens,
        )

    def _generate(self, contents, config):
        delay, retries, last_exc = RETRY_BASE_DELAY, 0, None
        for attempt in range(RETRY_MAX + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_id, contents=contents, config=config)
                return resp, retries
            except self._errors.APIError as e:
                last_exc = e
                if attempt < RETRY_MAX and self.is_retryable(e):
                    retries += 1
                    print(f"    transient error ({getattr(e, 'code', '?')}); "
                          f"retry {retries}/{RETRY_MAX} in {delay:.1f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise last_exc

    @staticmethod
    def _extract_text(response):
        candidate = response.candidates[0] if response.candidates else None
        text = ""
        try:
            text = response.text or ""
        except Exception:
            if candidate and candidate.content and candidate.content.parts:
                text = "".join(getattr(p, "text", "") or "" for p in candidate.content.parts)
        finish = "unknown"
        if candidate is not None:
            fr = getattr(candidate, "finish_reason", None)
            finish = getattr(fr, "name", str(fr)) if fr is not None else "unknown"
        return text, finish

    @staticmethod
    def _usage(response):
        usage = getattr(response, "usage_metadata", None)
        return (getattr(usage, "prompt_token_count", None) if usage else None,
                getattr(usage, "candidates_token_count", None) if usage else None,
                getattr(usage, "thoughts_token_count", None) if usage else None)

    def _content(self, role, text):
        return self._types.Content(role=role, parts=[self._types.Part(text=text)])

    def single_turn(self, system_prompt, user_prompt, temperature, max_tokens):
        cfg = self.build_config(system_prompt, temperature, max_tokens)
        response, retries = self._generate(user_prompt, cfg)
        text, finish = self._extract_text(response)
        prompt_tokens, completion_tokens, thoughts_tokens = self._usage(response)
        return {
            "response_text": text,
            "finish_reason": finish,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "thoughts_tokens": thoughts_tokens,
            "retries": retries,
        }

    def build_priming(self, system_prompt, turns, temperature, max_tokens):
        cfg = self.build_config(system_prompt, temperature, max_tokens)
        pairs, contents, total_retries = [], [], 0
        for turn in turns:
            turn_contents = contents + [self._content("user", turn)]
            resp, retries = self._generate(turn_contents, cfg)
            total_retries += retries
            reply, _finish = self._extract_text(resp)
            pairs.append((turn, reply))
            contents = turn_contents + [self._content("model", reply)]
        return pairs, contents, total_retries

    def call_final(self, system_prompt, state, payload, temperature, max_tokens):
        cfg = self.build_config(system_prompt, temperature, max_tokens)
        contents = state + [self._content("user", payload)]
        resp, retries = self._generate(contents, cfg)
        text, finish = self._extract_text(resp)
        prompt_tokens, completion_tokens, thoughts_tokens = self._usage(resp)
        return {
            "response_text": text,
            "finish_reason": finish,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "thoughts_tokens": thoughts_tokens,
            "retries": retries,
        }

class GPT4oMiniProvider:
    def __init__(self, model_id, api_key, top_p, top_logprobs_k):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model_id = model_id
        self.top_p = top_p
        self.top_logprobs_k = top_logprobs_k

    @staticmethod
    def _position_0(choice, out):
        if choice.logprobs and choice.logprobs.content:
            first = choice.logprobs.content[0]
            out["position_0_chosen"] = {"token": first.token, "logprob": first.logprob}
            out["position_0_top_logprobs"] = [
                {"token": t.token, "logprob": t.logprob} for t in first.top_logprobs
            ]

    def single_turn(self, system_prompt, user_prompt, temperature, max_tokens,
                    capture_logprobs):
        kwargs = {
            "model":self.model_id,
            "temperature": temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        }
        if capture_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.top_logprobs_k

        response = self.client.chat.completions.create(**kwargs)
        choice   = response.choices[0]

        out = {
            "response_text": choice.message.content or "",
            "finish_reason": choice.finish_reason,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
        if capture_logprobs:
            self._position_0(choice, out)
        return out

    def _create(self, messages, temperature, max_tokens, want_logprobs):
        kwargs = {
            "model": self.model_id,
            "temperature": temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if want_logprobs:
            kwargs["logprobs"]     = True
            kwargs["top_logprobs"] = self.top_logprobs_k

        delay, retries, last_exc = RETRY_BASE_DELAY, 0, None
        for attempt in range(RETRY_MAX + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0], resp.usage, retries
            except Exception as e:
                last_exc = e
                status = getattr(e, "status_code", None)
                transient = status in RETRY_ON_CODES or "rate limit" in str(e).lower()
                if attempt < RETRY_MAX and transient:
                    retries += 1
                    print(f"    transient error ({status or '?'}); "
                          f"retry {retries}/{RETRY_MAX} in {delay:.1f}s")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise
        raise last_exc

    @staticmethod
    def _messages(system_prompt, pairs, final_user):
        messages = [{"role": "system", "content": system_prompt}]
        for u, a in pairs:
            messages += [{"role": "user", "content": u},
                         {"role": "assistant", "content": a}]
        messages += [{"role": "user", "content": final_user}]
        return messages

    def build_priming(self, system_prompt, turns, temperature, max_tokens):
        pairs, total_retries = [], 0
        for turn in turns:
            messages = self._messages(system_prompt, pairs, turn)
            choice, _usage, retries = self._create(
                messages, temperature, max_tokens, want_logprobs=False)
            total_retries += retries
            pairs.append((turn, choice.message.content or ""))
        return pairs, pairs, total_retries

    def call_final(self, system_prompt, state, payload, temperature, max_tokens,
                   capture_logprobs):
        messages = self._messages(system_prompt, state, payload)
        choice, usage, retries = self._create(
            messages, temperature, max_tokens, want_logprobs=capture_logprobs)
        out = {
            "response_text": choice.message.content or "",
            "finish_reason": choice.finish_reason,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "retries": retries,
        }
        if capture_logprobs:
            self._position_0(choice, out)
        return out

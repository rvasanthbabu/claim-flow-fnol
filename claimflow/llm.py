"""LLM back-ends: real Amazon Bedrock (Converse API), direct OpenAI, and an offline deterministic mock."""
import base64
import json
import re
import uuid

import boto3
from openai import OpenAI

from claimflow import config


class BedrockLLM:
    def __init__(self):
        self.client = boto3.client("bedrock-runtime", region_name=config.AWS_REGION)

    def converse(self, system, messages, tools):
        kw = dict(modelId=config.MODEL_ID, system=[{"text": system}], messages=messages,
                  toolConfig={"tools": tools},
                  inferenceConfig={"maxTokens": config.CONVERSE_MAX_TOKENS, "temperature": config.CONVERSE_TEMPERATURE})
        if config.GUARDRAIL_ID:
            kw["guardrailConfig"] = {"guardrailIdentifier": config.GUARDRAIL_ID,
                                     "guardrailVersion": config.GUARDRAIL_VERSION}
        r = self.client.converse(**kw)
        return r["output"]["message"], r["stopReason"]


class OpenAILLM:
    """Direct OpenAI Chat Completions backend. Converts to/from the same Bedrock
    Converse-style message shape the rest of the app (agent.py, tools.py) uses,
    so no other code needs to know which provider is active."""

    def __init__(self):
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set. Set it as an environment variable.")
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model = config.OPENAI_MODEL

    @staticmethod
    def _to_openai_tools(tool_specs):
        out = []
        for t in tool_specs:
            spec = t["toolSpec"]
            out.append({"type": "function", "function": {
                "name": spec["name"], "description": spec.get("description", ""),
                "parameters": spec["inputSchema"]["json"]}})
        return out

    @staticmethod
    def _to_openai_messages(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            content = m["content"]
            text_parts, image_parts, tool_calls, tool_results = [], [], [], []
            for b in content:
                if "text" in b:
                    text_parts.append(b["text"])
                elif "image" in b:
                    fmt = b["image"]["format"]
                    b64 = base64.b64encode(b["image"]["source"]["bytes"]).decode("ascii")
                    image_parts.append({"type": "image_url",
                                        "image_url": {"url": f"data:image/{fmt};base64,{b64}"}})
                elif "toolUse" in b:
                    tu = b["toolUse"]
                    tool_calls.append({"id": tu["toolUseId"], "type": "function",
                                       "function": {"name": tu["name"], "arguments": json.dumps(tu["input"])}})
                elif "toolResult" in b:
                    tr = b["toolResult"]
                    result = tr["content"][0].get("json", {})
                    tool_results.append((tr["toolUseId"], json.dumps(result)))
            if tool_results:  # a Bedrock "toolResult" user turn maps to OpenAI "tool" messages
                for tool_call_id, result_text in tool_results:
                    out.append({"role": "tool", "tool_call_id": tool_call_id, "content": result_text})
                continue
            msg = {"role": m["role"]}
            if tool_calls:
                msg["tool_calls"] = tool_calls
                msg["content"] = "".join(text_parts) or None
            elif image_parts:
                msg["content"] = [{"type": "text", "text": "".join(text_parts)}] + image_parts
            else:
                msg["content"] = "".join(text_parts)
            out.append(msg)
        return out

    def converse(self, system, messages, tools):
        kw = dict(model=self.model, messages=self._to_openai_messages(system, messages),
                  temperature=config.CONVERSE_TEMPERATURE, max_tokens=config.CONVERSE_MAX_TOKENS)
        if tools:
            kw["tools"] = self._to_openai_tools(tools)
        resp = self.client.chat.completions.create(**kw)
        msg = resp.choices[0].message
        if msg.tool_calls:
            content = [{"toolUse": {"toolUseId": tc.id, "name": tc.function.name,
                                    "input": json.loads(tc.function.arguments or "{}")}}
                      for tc in msg.tool_calls]
            return {"role": "assistant", "content": content}, "tool_use"
        return {"role": "assistant", "content": [{"text": msg.content or ""}]}, "end_turn"


class MockLLM:
    """Scripted stand-in used for offline tests: it makes the same tool-use decisions a good model should,
    so the tools, database and triage rules can be tested end to end without AWS. It is NOT a language model."""

    LOSS_KEYWORDS = [("glass", ["windshield", "glass"]), ("water_damage", ["water", "pipe", "leak"]),
                     ("fire", ["fire", "burn"]), ("storm", ["hail", "storm"]),
                     ("theft", ["stolen", "theft", "burglar"]),
                     ("collision", ["collision", "bumper", "rear-end", "hit", "crash", "accident", "car", "fender"])]

    @staticmethod
    def _say(text):
        return {"role": "assistant", "content": [{"text": text}]}, "end_turn"

    @staticmethod
    def _call(name, args):
        return {"role": "assistant", "content": [{"toolUse": {"toolUseId": uuid.uuid4().hex[:12],
                                                              "name": name, "input": args}}]}, "tool_use"

    @staticmethod
    def _tool_state(messages):
        names, state = {}, {}
        for m in messages:
            for b in m["content"]:
                if "toolUse" in b:
                    names[b["toolUse"]["toolUseId"]] = b["toolUse"]["name"]
                if "toolResult" in b:
                    state[names[b["toolResult"]["toolUseId"]]] = b["toolResult"]["content"][0]["json"]
        return state

    def _extract(self, text):
        t = text.lower()
        pid = re.search(r"POL-\d{4}", text, re.I)
        dt = re.search(r"\d{4}-\d{2}-\d{2}", text)
        photo = re.search(r"\[Attached photo: (.+?)\]", text)
        loc = re.search(r"Location:\s*([^.\n]+)", text)
        loss = next((k for k, kws in self.LOSS_KEYWORDS if any(re.search(r"\b" + w, t) for w in kws)), "collision")
        negated = re.search(r"no injur|nobody (was )?(hurt|injured)|no one (was )?(hurt|injured)", t)
        injury = bool(re.search(r"injur|hurt|hospital|ambulance", t)) and not negated
        return {"policy_id": pid.group(0).upper() if pid else None, "loss_date": dt.group(0) if dt else None,
                "photo": photo.group(1) if photo else None, "location": loc.group(1).strip() if loc else "",
                "loss_type": loss, "injury": injury, "description": re.sub(r"\[Attached.*?\]", "", text).strip()[:300]}

    def converse(self, system, messages, tools):
        user_text = " ".join(b["text"] for m in messages if m["role"] == "user" for b in m["content"] if "text" in b)
        s, f = self._tool_state(messages), self._extract(user_text)
        if not f["policy_id"] or not f["loss_date"]:
            return self._say("I'm sorry to hear that. To open your claim I need your policy number (like POL-1234) "
                             "and the date of the loss. Could you share those?")
        if "validate_policy" not in s:
            return self._call("validate_policy", {"policy_id": f["policy_id"], "loss_type": f["loss_type"],
                                                  "loss_date": f["loss_date"]})
        if not s["validate_policy"].get("valid"):
            return self._say(f"I can't open a claim: {s['validate_policy'].get('reason')} "
                             "A human agent can review your options.")
        if f["photo"] and "assess_damage" not in s:
            return self._call("assess_damage", {"photo_ref": f["photo"], "loss_type": f["loss_type"]})
        a = s.get("assess_damage")
        a = None if (not a or "error" in a) else a
        if "create_claim" not in s:
            args = {"policy_id": f["policy_id"], "loss_type": f["loss_type"], "loss_date": f["loss_date"],
                    "location": f["location"], "description": f["description"], "injury": f["injury"]}
            if a:
                args.update(severity=a["severity"], est_cost=a["est_cost"], confidence=a["confidence"],
                            photo_ref=f["photo"])
            return self._call("create_claim", args)
        if "error" in s["create_claim"]:
            return self._say("I couldn't create the claim: " + s["create_claim"]["error"])
        cid = s["create_claim"]["claim_id"]
        if "assign_adjuster" not in s:
            return self._call("assign_adjuster", {"claim_id": cid})
        if "send_notification" not in s:
            return self._call("send_notification", {"claim_id": cid})
        return self._say(f"Your claim {cid} has been created and routed to {s['assign_adjuster']['queue']}. "
                         "A confirmation email is on its way.")

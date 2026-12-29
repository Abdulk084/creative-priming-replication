# Creative primer template pool (32 templates)

## What this is

The paper trains the primer model with "a pool of 32 custom-written creative primer prompt templates"
(main.tex, Training data paragraph, and the Templates appendix, which calls the published one "1 of 32
used during training"). Only one of the 32 is published. This folder holds a full pool of 32 so we can
train the way the paper did.

- `template_01.txt` is a byte-for-byte copy of the published template,
  `paper/source/creative_priming_template.txt`.
- `template_02.txt` to `template_32.txt` are OUR RECONSTRUCTION. They are not the authors' text. We do
  not know what the authors' other 31 templates said. These were written by us (Claude, in this project)
  to play the same role.

Evaluation should keep using only the published template (template_01), as the paper says
("Evaluation uses the creative primer prompt template in Figure ...").

## How they were made

1. We read the three templates that matter closely:
   - the published primer template (what the primer model is asked to do),
   - the response template (the primer is pasted in as "Guidance:" under the prompt, and the response
     model is told the prompt wins if the two conflict),
   - the primer judge template (the reward judge). It scores five things, each 0 to 100: specificity,
     thinking strategy, content focus, prompt faithfulness and focus. It also has a 0/1 direct_address
     check. In our code (cp/judges.py) direct_address multiplies the whole judge score, so a primer that
     says "the model should..." gets zero judge reward.
2. We listed what the published template fixes (see "Held fixed" below).
3. We picked 31 different angles on creative preparation and wrote one template per angle, by hand,
   the way a team writing variants would: same job, same rules, different framing and emphasis.
4. We checked every angle against the judge, so no template pushes primers toward something the judge
   punishes (see "Guarding against the judge's penalties").
5. We ran `check_templates.py` (below).

## Held fixed in all 32

- The only placeholder is `{original_prompt}`, used once, exactly as in the published template.
- The same ending: a line `Prompt:`, then `{original_prompt}`, then one newline. The user prompt is
  always the last thing the primer model reads. No other braces appear anywhere.
- The five rules the published template sets, reworded but always present:
  1. this is meta-level guidance, not an answer to the task;
  2. write "a few sentences";
  3. focus on substance (ideas, angles, reasoning), not on style, tone or formatting;
  4. the advice must be specific to this prompt, not generic;
  5. do not answer the prompt or include example content.
- Similar length: the published one is 535 bytes (84 words). Ours are 552 to 640 bytes (88 to 111
  words), mean 582. So about 10 percent longer on average.
- Plain ASCII in templates 02 to 32. Template 01 keeps the authors' one em-dash because it is a byte
  copy.

## What varies

- The angle (the main thing). Each template points the advice at one way into the prompt:

| # | Angle |
|---|---|
| 01 | published: substantive ideas, perspectives or angles in general |
| 02 | the hidden assumption most answers make |
| 03 | the predictable first answer, and what it leaves out |
| 04 | an overlooked point of view |
| 05 | the prompt's own limits (form, length, audience) as a source of ideas |
| 06 | the mechanism underneath: what causes or drives things |
| 07 | the audience: what the reader already knows |
| 08 | the central tension in the prompt |
| 09 | time: before, after, change (with a fallback if time does not fit) |
| 10 | scale: zoom in on a detail or out to the system |
| 11 | concrete knowledge and real-world particulars to draw on |
| 12 | a distant field's way of thinking (with a fallback) |
| 13 | what is really at stake |
| 14 | the question behind the question |
| 15 | the parts of the problem, and which one has the most room |
| 16 | insider knowledge that an outsider would miss |
| 17 | inversion: the most revealing reversal |
| 18 | the edges of the subject, where usual rules stop holding |
| 19 | consequences further down the line |
| 20 | an editor who has seen the same answers too often |
| 21 | questions to ask yourself, all serving one line of thinking |
| 22 | one central insight, developed in depth |
| 23 | purpose: what the subject is for |
| 24 | the hidden comparison an answer makes |
| 25 | what would surprise an expert reader but still fit (and stay accurate) |
| 26 | motivation: who wants what, and what stands in the way |
| 27 | what the prompt leaves open |
| 28 | how an expert thinks differently from a newcomer |
| 29 | why the typical answer is typical |
| 30 | the one word or detail that carries the most weight |
| 31 | a short preparation process: notice, question, find the idea |
| 32 | the hidden difficulty that makes the prompt hard |

- The role line at the top (advisor, coach, editor, planning step, strategist, and so on).
- How the one who answers is named: "another language model" (like the published one), "the model
  that will respond", "the responder", or not named at all.
- Whether there is an explicit direct-address line ("address the responder as you", "phrase it as
  direct instructions"). 15 of the 31 have one. Every template that mentions a "model" has one.
- Wording of the five fixed rules, and which words get capital-letter emphasis (MUST, THIS, CONTENT).

The most similar pair of templates shares about 37 percent of its text (difflib ratio). The average
pair shares about 16 percent.

## Guarding against the judge's penalties

- Direct address: the published template says "help another language model", which invites primers
  like "the model should...". That gets zero reward. So no new template names a "model" without also
  asking for "you" or plain instructions.
- Content focus: no template is about style, voice, form or presentation. Angles that could slide into
  style are written as content. For example, 12 says to use the distant field "as a source of ideas, not
  as a metaphor or framing device", and 15 says it is about the problem, "not the structure or format of
  the output".
- Thinking strategy: templates ask for ways to think (what to notice, question, compare), never for a
  script of the answer. 21 and 31 ask directly for "ask yourself" style steps, which the judge scores
  highest.
- Prompt faithfulness: angles that could bend a prompt (time, scale, distant field, inversion, edges,
  what is left open) say to stay within what the prompt asks, and some give a fallback angle.
- Focus: templates ask for one angle, not a list. 21, 22 and 31 say so outright.
- "Must BE a primer": the judge fails text that reads like instructions for writing advice. 22 and 32
  say "write the advice itself". We also avoided meta phrases a small model might copy word for word.

A hint about the authors' own pool: the judge template's failure examples include "craft advice that
focuses on a specific lens", "prescribe a narrow limitation that forces originality", and style-only
advice such as "write your response as a poem" or "use vivid metaphors". This suggests (a guess, not a
fact) that some of the authors' 32 templates were lens-based or constraint-based, and that their primer
model sometimes copied the template's own words. We kept lens and constraint angles (04, 05, 12) but
wrote them so the primer applies the idea to the prompt instead of repeating the instruction.

## How to use them in training (our guess; the paper does not say)

- Pick one template per prompt, at random, and use it for all 8 primers of that prompt. Then the
  group-relative advantage compares primers that saw the same instruction. With TRL this happens by
  itself if the template is chosen when the dataset row is built, because each row is repeated for the
  whole group.
- Draw a new template for each epoch, with a fixed seed, so a run can be resumed exactly.
- Only the primer model's input changes. The response model, the reward model and the primer judge
  still get the ORIGINAL prompt, as now.
- Nothing in `cp/` or `scripts/` uses this folder yet. Wiring it in is a separate change.

## Limits and honest notes

- These 31 are a stand-in. Results trained with them are "trained with a reconstructed pool of 32",
  not the authors' pool, and should be reported that way.
- Our pool is probably a bit more judge-aware than the authors' (for example the direct-address lines),
  so early judge scores may be higher than in the paper.
- A cheap check before a full run, once the GPU is free: have the untrained primer model write a few
  primers per template on about 10 prompts, score them with the primer judge, and rewrite any template
  whose scores or direct_address rate fall well below template_01.

## Check script

`python gaps/primer_templates/check_templates.py` (only reads files; does not import project code).

Hard checks: all 32 files exist and no extras; template_01 is byte-identical to the published file;
`{original_prompt}` appears exactly as often as in the published one (once); no other braces; same
ending as the published one; a test fill (same single-pass rule as cp/templates.py) works; templates 02
to 32 are plain ASCII; no two files are the same. Soft checks print length, a keyword test for the five
fixed rules, and how similar the templates are to each other.

Last run: `RESULT: PASS (32 templates, all hard checks passed)`, all five rules found in every file.

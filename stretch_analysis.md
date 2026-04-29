
## Analysis stretch
Add the EntityRuler improved the spaCy pipeline by identifying climate-specific entities such as:
 `POLICY`, `CLIMATE_EVENT`, `REPORT`, and `THRESHOLD`,
which were not captured by the base NER model. When the EntityRuler was added before the built-in NER component, the total extracted entities increased from 1202 to 1207 and the F1 score improved slightly from 0.0914 to 0.0921. This indicates that placing the rule-based component before the statistical model allowed custom patterns to take priority and improved recall without harming precision. When the EntityRuler was added after the NER component, the total entities increased only to 1206 and the F1 score remained nearly unchanged at 0.0913, showing that the statistical model overrode some rule-based matches. Overall, the rule-based enhancement provided a modest improvement, with the `before="ner"` configuration producing the best performance.

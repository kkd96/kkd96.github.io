---
permalink: /
title: "About Me"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

I am Kai Ding (丁凯), a postdoctoral researcher in the Department of Mathematics at Southern University of Science and Technology (SUSTech). I study stochastic control and its applications to mathematical finance.

[Curriculum vitae]({{ '/cv/' | relative_url }}) · [MathSciNet]({{ site.author.mathscinet }}) · [ResearchGate]({{ site.author.researchgate }})

{% include academic-background.html %}

## Research Interests

<ul>
{% for interest in site.data.cv.interests %}
  <li>{{ interest.name | escape }}</li>
{% endfor %}
</ul>

## Publications

### 2026

- Kai Ding; Xun Li; Siyu Lv; Xin Zhang. [An Infinite Horizon Sufficient Stochastic Maximum Principle for Regime-Switching Diffusions and Applications](https://doi.org/10.1007/s10957-026-03010-5). *Journal of Optimization Theory and Applications*, 209 (2026), Paper No. 69.

### 2025

- Kai Ding; Siyu Lv; Jie Xiong; Xin Zhang. [Infinite Horizon Linear-Quadratic Leader-Follower Stochastic Differential Games for Regime Switching Diffusions](https://link.springer.com/article/10.1007/s00245-025-10305-y). *Applied Mathematics & Optimization*, 92 (2025), Paper No. 25.
- Kai Ding; Xun Li; Siyu Lv; Zuo Quan Xu. [Infinite horizon discounted LQ optimal control problems for mean-field switching diffusions](https://www.sciencedirect.com/science/article/abs/pii/S016769112500194X). *Systems & Control Letters*, 204 (2025), Paper No. 106212.

### 2024

- Fan Wu; Yang Shen; Xin Zhang; Kai Ding. [Optimal Claim-Dependent Proportional Reinsurance Under a Self-Exciting Claim Model](https://link.springer.com/article/10.1007/s10957-024-02429-y). *Journal of Optimization Theory and Applications*, 201 (2024), 1229--1255.

[All publications and preprints]({{ '/publications/' | relative_url }})

## Contact

Email me at [{{ site.author.email }}](mailto:{{ site.author.email }}) (SUSTech) or [{{ site.data.cv.basics.personalEmail }}](mailto:{{ site.data.cv.basics.personalEmail }}) (personal).

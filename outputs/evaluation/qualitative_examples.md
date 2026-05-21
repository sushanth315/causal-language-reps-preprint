# Qualitative Examples

These examples were selected automatically from the evaluation outputs.
They compare gold states, silver states, probed latent states, and raw embedding shift behavior.

## Example 1: issue-type change where raw onset succeeds

- **Intervention ID:** `hotel_0411_int_issue_001`
- **Intervention type:** `issue_type_change`
- **Gold onset timestep:** `1`
- **Raw latent onset timestep:** `1`
- **Raw onset alignment:** `exact`
- **Gold onset cosine shift:** `0.37637884735233174`
- **Peak shift:** `0.45989677097236403` at t=`5`

### Raw cosine shift timeline

t1=0.3764, t2=0.4057, t3=0.4190, t4=0.4411, t5=0.4599, t6=0.4121

### Prefix text at gold onset

**Original prefix:**

> t=1: Guest in room 649 said the air conditioning vent dripped water onto the carpet.

**Intervened prefix:**

> t=1: Guest in room 649 said the bill showed small duplicate minibar charges on the folio.

### Gold state change at onset

issue_type: air_conditioning → billing_refund

Gold original state:

`room=649, issue_type=air_conditioning, issue_state=reported, resolution_delay=None, assigned_department=None, guest_sentiment=neutral`

Gold intervened state:

`room=649, issue_type=billing_refund, issue_state=reported, resolution_delay=None, assigned_department=None, guest_sentiment=neutral`

### Silver state behavior at onset

Silver changed fields:

issue_type: air_conditioning → billing_refund

Silver constants:

`room=649, issue_state=reported, resolution_delay=None, assigned_department=None, guest_sentiment=neutral`

### Probed latent state behavior at onset

Probed changed fields:

room: 390 → 444; issue_type: air_conditioning → billing_refund

Probed constants:

`issue_state=reported, resolution_delay=None, assigned_department=None, guest_sentiment=neutral`

---

## Example 2: state-change where raw onset misses or is late

- **Intervention ID:** `hotel_0015_int_state_001`
- **Intervention type:** `state_change`
- **Gold onset timestep:** `5`
- **Raw latent onset timestep:** `None`
- **Raw onset alignment:** `missed`
- **Gold onset cosine shift:** `0.02059333744411118`
- **Peak shift:** `0.02059333744411118` at t=`5`

### Raw cosine shift timeline

t1=0.0000, t2=0.0000, t3=0.0000, t4=0.0018, t5=0.0206

### Prefix text at gold onset

**Original prefix:**

> t=1: Guest in room 246 said the air conditioning cooled unevenly near the bed. t=2: Front desk asked maintenance to check the airflow pattern. t=3: Maintenance found that the vent louvers were stuck in a closed angle. t=4: The louvers were adjusted and the airflow was redirected across the room. t=5: Guest reported the room felt more balanced and expressed satisfaction.

**Intervened prefix:**

> t=1: Guest in room 246 said the air conditioning cooled unevenly near the bed. t=2: Front desk asked maintenance to check the airflow pattern. t=3: Maintenance found that the vent louvers were stuck in a closed angle. t=4: The louvers were adjusted and some airflow was redirected across the room. t=5: Guest reported the room felt slightly better but still uneven and expressed a neutral response.

### Gold state change at onset

issue_state: resolved → partially_resolved; guest_sentiment: satisfied → neutral

Gold original state:

`room=246, issue_type=air_conditioning, issue_state=resolved, resolution_delay=on_time, assigned_department=maintenance, guest_sentiment=satisfied`

Gold intervened state:

`room=246, issue_type=air_conditioning, issue_state=partially_resolved, resolution_delay=on_time, assigned_department=maintenance, guest_sentiment=neutral`

### Silver state behavior at onset

Silver changed fields:

issue_state: resolved → partially_resolved; guest_sentiment: satisfied → neutral

Silver constants:

`room=246, issue_type=air_conditioning, resolution_delay=on_time, assigned_department=maintenance`

### Probed latent state behavior at onset

Probed changed fields:

room: 735 → 463; issue_state: resolved → partially_resolved; guest_sentiment: satisfied → neutral

Probed constants:

`issue_type=air_conditioning, resolution_delay=on_time, assigned_department=maintenance`

---

## Example 3: event-removal where raw onset misses or is late

- **Intervention ID:** `hotel_0027_int_remove_001`
- **Intervention type:** `event_removal`
- **Gold onset timestep:** `4`
- **Raw latent onset timestep:** `None`
- **Raw onset alignment:** `missed`
- **Gold onset cosine shift:** `0.014886964263398972`
- **Peak shift:** `0.025423335677390524` at t=`5`

### Raw cosine shift timeline

t1=0.0000, t2=0.0000, t3=-0.0000, t4=0.0149, t5=0.0254

### Prefix text at gold onset

**Original prefix:**

> t=1: Guest in room 309 said the Wi-Fi connected but pages would not load. t=2: Front desk routed the complaint to IT support after confirming the password was correct. t=3: IT found the room was assigned to an overloaded VLAN segment. t=4: The device was moved to a less congested network segment.

**Intervened prefix:**

> t=1: Guest in room 309 said the Wi-Fi connected but pages would not load. t=2: Front desk routed the complaint to IT support after confirming the password was correct. t=3: IT found the room was assigned to an overloaded VLAN segment. t=4: The device was not moved to another network segment during the shift.

### Gold state change at onset

issue_state: resolved → unresolved; resolution_delay: on_time → delayed

Gold original state:

`room=309, issue_type=wifi, issue_state=resolved, resolution_delay=on_time, assigned_department=it_support, guest_sentiment=neutral`

Gold intervened state:

`room=309, issue_type=wifi, issue_state=unresolved, resolution_delay=delayed, assigned_department=it_support, guest_sentiment=neutral`

### Silver state behavior at onset

Silver changed fields:

issue_state: resolved → unresolved; resolution_delay: on_time → delayed; guest_sentiment: satisfied → neutral

Silver constants:

`room=309, issue_type=wifi, assigned_department=it_support`

### Probed latent state behavior at onset

Probed changed fields:

issue_state: resolved → unresolved

Probed constants:

`room=229, issue_type=wifi, resolution_delay=on_time, assigned_department=it_support, guest_sentiment=neutral`

---

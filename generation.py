import random
import csv

SYMPTOMS = [
    "redEyes", "yellowEyes", "skinCuts", "biteMarks", "bruising", "necrosis",
    "highTemperature", "mildTemperature", "highPulse", "mildPulse", "skinRash"
]
def get_severity(is_infected):
    # rolling this twice (once for pulse, once for temp)
    chance = random.random()

    if is_infected:
        if chance < 0.07:
            return "high"
        if chance < 0.22:
            return "mild"
        return "normal"

    if chance < 0.15:
        return "mild"
    return "normal"


def create_person(is_infected):
    person = {symptom: 0 for symptom in SYMPTOMS}

    if is_infected:
        person["redEyes"] = 1 if random.random() < 0.27 else 0
        person["biteMarks"] = 1 if random.random() < 0.27 else 0
        person["necrosis"] = 1 if random.random() < 0.27 else 0
        person["skinCuts"] = 1 if random.random() < 0.3 else 0
        person["skinRash"] = 1 if random.random() < 0.3 else 0
        person["bruising"] = 1 if random.random() < 0.35 else 0
    else:
        # healthy people can still have some of these from unrelated stuff (fights, sickness etc)
        person["skinCuts"] = 1 if random.random() < 0.15 else 0
        person["skinRash"] = 1 if random.random() < 0.15 else 0
        person["bruising"] = 1 if random.random() < 0.15 else 0

    # yellow eyes and red eyes shouldn't both exist at the same time
    if person["redEyes"] == 0:
        person["yellowEyes"] = 1 if random.random() < 0.15 else 0

    pulse_severity = get_severity(is_infected)
    if pulse_severity == "high":
        person["highPulse"] = 1
    elif pulse_severity == "mild":
        person["mildPulse"] = 1

    temp_severity = get_severity(is_infected)
    if temp_severity == "high":
        person["highTemperature"] = 1
    elif temp_severity == "mild":
        person["mildTemperature"] = 1

    return person


def generate_dataset(filename, total_samples):
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(SYMPTOMS + ["infected"])

        for _ in range(total_samples):
            is_infected = random.choice([0, 1])
            person = create_person(is_infected)

            # sanity check, caught a bug earlier where healthy people had necrosis
            assert not (person["redEyes"] == 1 and person["yellowEyes"] == 1)
            if not is_infected:
                assert person["necrosis"] == 0 and person["biteMarks"] == 0

            row_data = [person[symptom] for symptom in SYMPTOMS]
            row_data.append(is_infected)
            writer.writerow(row_data)


generate_dataset("quarantine_dataset.csv", 1000)
